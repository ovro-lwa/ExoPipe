"""The served-removals gate of the deep run: what a new version no longer shows of the version served now, and by which rule. A seal
check ('served_removals_approved') of the switch of `serve --tier deep` (deep.switch_stage). The 10-minute switch's gate
(tenmin_removals) finds the causes of its own tier and is judged here by the same rule.

THE RULE (Gregg 2026-12-25): "generally speaking - aske me about rules and pipeline steps not about every random source that flips.
When the rules are approved, what ever happens to the catalog should just proceed, unless a source is labeled real (not lean-real or
probably real)".
- WHAT IS COMPARED is what a reader sees: each detection that a page of the served version shows (Pages: a member of a source of the
  page's catalog that the page's queue names) and no source on that page of the new version holds, under whatever name; and each row of
  the served catalog that the new one lacks, on a page or not. A detection that only changes its source or its name is no loss:
  a cell that is searched again numbers its detections anew, so each is followed by the place of its search peak (followed).
- EACH LOSS NEEDS ITS CAUSE (judge): the rule of the pipeline that made it, read from the records of the version itself, never
  recomputed: deep_causes here, tenmin_removals.matched. A cause counts when its rule stands in the configuration with its ruling
  (RULES: the key; CFG.ruled). Then the loss passes, without a list: the report gives the counts per page and rule, and the whole
  list is LIST_FILE beside the sealed version. A loss without such a cause REFUSES the switch: a fault of the code or a missing file,
  to be repaired, never a question to Gregg.
- A SOURCE LABELED EXACTLY "real" LEAVES NO PAGE WITHOUT GREGG'S WORD: while a page row that shows such a label now (page_labels;
  a row whose labels disagree shows each of them) would disappear, the switch refuses until an entry of catalog_conform.
  APPROVED_SERVED_REMOVALS names the label (label_key) with his ruling. One without a page row counts for every row within one beam,
  or, when no record gives its position, for every row of its Stokes. A row that stays but shows fewer detections passes and is
  named with the numbers. The labels lean-real and probably-real stop nothing; the rows that go with one are named in one line.
- THE ENTRIES of earlier rulings (catalog_conform.APPROVED_SERVED_REMOVALS(_FILES), serve.SUBLST_REMOVALS_FILES) name rows and sources
  that Gregg was shown one by one, before this rule. They stand as history (serve.SERVED_REMOVALS_HISTORY). One still passes a
  detection for which the gate finds a cause that is no rule of the configuration, when it records exactly that cause (never
  'unexplained', the lack of one).
- AN ENTRY THAT IS NOT NEEDED approves nothing, and no loss depends on it: the report names it and says why, history aside. One that
  matches nothing served, neither a detection nor a label, is most likely mistyped: the dry form REFUSES until it is corrected or
  marked as history. The switch goes on: an entry that has done its work matches nothing at the next one.

What is served must be complete (served_state): only a run that does not exist at all (a first publish) passes unchecked.

The seal judges the snapshot after the publish's views stage. The dry form (deep.removals_describe) reads the work directory, whose
main catalogs and queues the views stage has not rebuilt yet: read_state(derive=True) derives them with that stage's own selection code
in its read-only mode (derived_views). The former multiples pages of the deep run (lib/serve/retired.py) were a sample of their main
page too: what they showed counts as shown by it. The seal also refuses a version that still holds a product of theirs
(retired.leftovers).
"""
import collections
import csv
import functools
import json
import math
import os

from exopipe.common import sun_limits
from exopipe.phase3.core.record import Refusal
from exopipe.phase3.lib.serve import retired

ROW_FILES = ('master_catalog.csv', 'selected_all.csv')
REMOVED_FILE = 'master_catalog_removed.csv'     # the rows a version's own catalog step removed, each with its reason
REASON_REPORT = 'conform_judged_again.csv'      # conform_check.JUDGE_AGAIN_REPORT: the judge-again's removals, in the run
LIST_FILE = 'SERVED_REMOVALS.csv'               # every loss with its cause, beside VERSION.json and MANIFEST.tsv of the sealed version
LIST_COLS = ('page', 'band', 'cand_id', 'page_row', 'the_row', 'cause', 'why', 'rule', 'ruling')
SINGLE_TESTS = ('sigma-stack singleton', '7-8 sigma size/axis (source)', 'source below 7 sigma, unpromoted')   # the builder's
FORMER_CHAIN = 'former multiples chain, below its floor'
UNEXPLAINED = 'unexplained'     # no rule
NEW = 'new:'                    # before the name of a new detection that a served one had, of another place (followed)
PLACE_COLS = ('cand_id', 'lst', 'date', 'band', 'stokes', 'ra', 'dec')
SAME_PLACE_ARCMIN = 0.1         # two search peaks of one image this near are one pixel: a tolerance of rounding, not a match radius
# the causes of a deep loss: the configuration key of the rule (by Stokes where they have one each). A cause that is not here, or
# whose key has no ruling, approves nothing
SINGLES_RULES = dict(zip(SINGLE_TESTS, ('catalog_grouping.MULTIPLES_RULE', 'catalog_associate.SIZE_GATE_7_8',
                                        'catalog_associate.E_PROMOTE')))
RULES = {'elevation': 'catalog_conform.DEEP_ELEV_FLOOR_DEG', 'daytime': 'catalog_conform.DAYTIME_SAMPLES',
         sun_limits.RULE: 'catalog_conform.TWILIGHT_RISING_DEG', sun_limits.RULE_HOUR: 'catalog_conform.SUN_HOUR_PARTLY_OUTSIDE',
         'jupiter-track': 'catalog_conform.JUPITER_TRACK_RADIUS_DEG', 'table': 'catalog_conform.TABLE_XM_EXEMPT',
         'noise': 'search_detect.SANITY_X', 'row-line': 'search_detect.SANITY_X',
         'size': {'I': 'search_detect.SIZE_RULE', 'V': 'search_detect.SIZE_ENVELOPE_V'}, 'excluded': 'serve.EXCLUSION_GATE_TIERS',
         FORMER_CHAIN: 'serve.DEEP_RETIRED_SNR_FLOOR', **SINGLES_RULES}
APPROVALS = 'catalog_conform.APPROVED_SERVED_REMOVALS'
APPROVALS_COLS = (['run', 'key', 'ruling'], ['run', 'key', 'ruling', 'cause'], ['run', 'key', 'ruling', 'item', 'cause'])
RULING_ID = 'R-'                # how the ledger's IDs of Gregg's rulings begin
# tests_per_instant.reason_kind of a catalog step's recorded reason -> the cause
KINDS = {'table': 'table', 'pulsar-group': 'table', 'daytime': 'daytime', 'twilight': 'daytime', 'elevation floor': 'elevation',
         sun_limits.RULE: sun_limits.RULE, sun_limits.RULE_HOUR: sun_limits.RULE_HOUR,
         'jupiter-track': 'jupiter-track', 'excluded epoch': 'excluded', 'size': 'size', 'axis ratio': 'size', 'size limit': 'size'}
# (catalog, directory in the run, Stokes of its page index): the main catalogs, the multiples fork's, its pages' views
SOURCE_DIRS = (('V', 'source_catalogs_V', 'V'), ('I', 'source_catalogs_I', 'I'),
               ('V_fsb', 'source_catalogs_V_fsb', 'V'), ('V_fwb', 'source_catalogs_V_fwb', 'V'),
               ('I_fsb', 'source_catalogs_I_fsb', 'I'), ('I_fwb', 'source_catalogs_I_fwb', 'I'),
               ('V_multi', 'views/source_catalogs_V_multi', 'V'), ('I_multi', 'views/source_catalogs_I_multi', 'I'))
REQUIRED_DIRS = ('source_catalogs_V', 'source_catalogs_I')      # with ROW_FILES: what every served version holds
# the served queues under judgements/ and the catalog whose sources each names: the deep pages' queues (serve.PAGES
# deep: queue, mchain_queue) and the stratified pages' (p8791 I, p8792 V: --queue judgements/queue_strat_<S>.txt with
# --catalog-dir source_catalogs_<S>, the serve registry)
QUEUES = (('queue_p3s3_V.txt', 'V'), ('queue_p3s3_I.txt', 'I'), ('queue_p3s3_V_multi.txt', 'V_multi'),
          ('queue_p3s3_I_multi.txt', 'I_multi'), ('queue_strat_V.txt', 'V'), ('queue_strat_I.txt', 'I'))
SAMPLE_QUEUES = ('queue_strat_V.txt', 'queue_strat_I.txt')      # a fixed sample of page ids, not the page of a catalog
QUEUE_DIR = 'judgements'
SURVIVORS, MEMBERS = '_sources_survivors.csv', '_source_members.csv'


# what a tier's served run serves, for read_state / compare / judge / served_state - each field as ROW_FILES, SOURCE_DIRS,
# QUEUES, REQUIRED_DIRS: DEEP the deep run's (the default of every function here), lib/serve/tenmin_removals.LAYOUT the
# 10-minute cumulative's
Layout = collections.namedtuple('Layout', 'row_files source_dirs queues required_dirs')
DEEP = Layout(ROW_FILES, SOURCE_DIRS, QUEUES, REQUIRED_DIRS)
TENMIN = 'SLSTB'                # the run label of the 10-minute approvals: serve.RUN_NAME['sublst'] is Run_SLSTB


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


def label_key(journal, sid):
    """The key of an approval that names a label, not something served: a label of real type that may go without a page row
    (journals.moved_labels) is approved by its journal directory and its id."""
    return f'{journal}:{sid}'


def is_label_key(key):
    """whether ``key`` is a label_key: a source key (source_key) has a '/', a cand_id no ':'"""
    return ':' in key and '/' not in key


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
            out[(cat, band, r['source_id'])] = {'identity': r.get('identity_id') or '',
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
    """What ``run`` serves: {'run', 'rows': {file: set of cand_ids}, 'sources': {(catalog, band, source_id): {'identity', 'members'
    (frozenset of cand_ids), 'snr' {cand_id: S/N or None}; the last not of a derived one}}, 'queues': {queue name: {(J-name, band):
    [page ids]}}, 'removed': the cand_ids of REMOVED_FILE (empty when the run holds none), 'absent': [the catalog directories of
    SOURCE_DIRS and the queues of QUEUES the run does not hold]}. ``derive``: the main catalogs, the multiples views and their queues as
    the publish's views stage would rebuild them (derived_views), the dry form's reading of a work directory. ``layout``: what the run
    serves (Layout; default DEEP)."""
    lay = layout or DEEP

    def ids(name):
        p = os.path.join(run, name)
        return {r['cand_id'] for r in _rows(p, ('cand_id',))} if os.path.isfile(p) else set()
    rows, removed = {name: ids(name) for name in lay.row_files}, ids(REMOVED_FILE)
    sources, absent = {}, []
    for cat, sub, _st in lay.source_dirs:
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
            for r in _rows(os.path.join(d, fn), ('source_id',)):
                sid = r['source_id']
                sources[(cat, band, sid)] = {'identity': r.get('identity_id') or '',
                                             'members': frozenset(members.get(sid, ())),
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


def compare(served, new, layout=None):
    """What ``new`` (read_state) no longer serves of ``served``, by name, for a report (deep._differences) and the 10-minute audit
    (lib/catalog/audit_sublst.py); the gate judges each detection (judge). A source is followed by its detections: it is kept when each
    one that the new catalog holds is a member of a source of the same catalog and band, under any name, and at least one is.
    {'rows': {cand_id: [the files that lost it, or the catalog directory of the source that alone showed it]}, 'sources': [lost
    source], 'queues': [lost queue entry], 'notes': [text], 'kept', 'added_sources', 'n_sources', 'n_queued'}. A lost source:
    {'key', 'catalog', 'band', 'source_id', 'identity', 'members', 'members_gone' (catalog rows the new catalog lacks), 'unshown' (its
    members that the new catalog holds and no source of its catalog and band does), 'why' (text)}. A lost queue entry: {'key', 'queue',
    'pages' (the served page ids), 'unnamed' (the source_ids the new queue would have to name)}; a fixed sample (SAMPLE_QUEUES) keeps
    an entry that it still names."""
    lay = layout or DEEP
    lost_rows = {}
    for name in lay.row_files:
        for c in served['rows'][name] - new['rows'][name]:
            lost_rows.setdefault(c, []).append(name)
    holders = {}                # (catalog, band, cand_id) -> the new sources whose member it is
    for (cat, band, sid), s in new['sources'].items():
        for m in s['members']:
            holders.setdefault((cat, band, m), set()).add(sid)
    lost, notes, moved, into = [], [], {}, {}
    in_new, was = new['rows']['master_catalog.csv'], served['rows']['master_catalog.csv']
    subdir = {cat: sub for cat, sub, _ in lay.source_dirs}
    for (cat, band, sid), s in sorted(served['sources'].items()):
        key = source_key(cat, band, sid)
        at = {m: holders.get((cat, band, m), set()) for m in s['members']}
        names = sorted(set().union(*at.values()))
        unshown = sorted(m for m in at if not at[m] and m in in_new)
        for m in at:
            if not at[m] and m not in in_new and m not in was and subdir[cat] not in lost_rows.setdefault(m, []):
                lost_rows[m].append(subdir[cat])        # only its source showed it
        same = new['sources'].get((cat, band, sid))
        if not s['members'] and same:                   # nothing to follow it by: its own name alone
            names = [sid]
        if not names or unshown:
            why = []
            if unshown:
                why.append(f'still in the catalog, in no {cat} source of {band}: {", ".join(unshown)}'
                           + (f' (its others: {", ".join(names)})' if names else ''))
            if same and sid not in names:
                why.append(f'the new source of its name holds {", ".join(sorted(same["members"])) or "no detection"}')
            lost.append({'key': key, 'catalog': cat, 'band': band, 'source_id': sid, 'identity': s['identity'],
                         'members': sorted(s['members']), 'members_gone': sorted((s['members'] & was) - in_new),
                         'unshown': unshown, 'why': '; '.join(why)})
            continue
        moved[(cat, band, sid)] = names
        for n in names:
            into.setdefault((cat, band, n), []).append(sid)
        if len(names) > 1:
            notes.append(f'{key}: split, its detections are served under {len(names)} names now: ' + '; '.join(
                f'{n} ({", ".join(sorted(m for m in at if n in at[m]))})' for n in names))
        elif names != [sid]:
            notes.append(f'{key}: served as {names[0]} now')
        left = sorted(m for m in at if not at[m])
        if left:
            notes.append(f'{key}: kept, without {len(left)} of its {len(at)} members ({", ".join(left)}: no longer in the catalog)')
    notes += [f'{source_key(*k)}: holds detections of {len(v)} served sources: {", ".join(v)}'
              for k, v in sorted(into.items()) if len(v) > 1]
    lost_q, n_queued = [], 0
    for name, cat in lay.queues:
        cat = _queue_catalog(lay, name, cat, served['sources'])
        nq = new['queues'].get(name, {})                # a queue the new version does not hold names nothing
        for (j, band), pids in sorted(served['queues'].get(name, {}).items()):
            n_queued += 1
            unnamed = [n for n in moved.get((cat, band, j), [j]) if (n, band) not in nq]
            if unnamed and not (name in SAMPLE_QUEUES and (j, band) in nq):
                lost_q.append({'key': source_key(cat, band, j), 'queue': name, 'pages': pids, 'unnamed': unnamed})
    return {'rows': lost_rows, 'sources': lost, 'queues': lost_q, 'notes': notes, 'kept': len(moved),
            'added_sources': len(set(new['sources']) - set(into)), 'n_sources': len(served['sources']), 'n_queued': n_queued}


def run_label(label):
    """A deep run label as serve's plan holds it: 'Run_P3S5' and 'P3S5' are the same run."""
    label = (label or '').strip()
    return label[4:] if label.startswith('Run_') else label


class Past(tuple):
    """An entry of an earlier ruling, kept as history (serve.SERVED_REMOVALS_HISTORY)."""


def is_entry(e):
    """True for (run label, key, ruling ID) or that with the entry's own cause: 3 or 4 non-empty strings, the ruling an ID of the
    ledger's rulings (RULING_ID)."""
    return (isinstance(e, (tuple, list)) and len(e) in (3, 4) and all(isinstance(x, str) and x.strip() for x in e)
            and e[2].startswith(RULING_ID))


def approvals(entries, label):
    """{key: (ruling ID, the cause the entry records or '', whether it is history)} of the ``entries`` (entries()) of the run ``label``;
    another run's are ignored. The key is a cand_id or a source key of the served version, or a label_key. Refusal, at every run's switch,
    for an entry of another form, for a label_key with a cause (a label has none, and nothing would check it), and for a (run, key) that
    repeats: one key, one approval."""
    if not run_label(label):
        raise Refusal(f'{APPROVALS}: no run label to select the approvals by')
    out, seen = {}, {}
    for e in entries:
        if not is_entry(e):
            raise Refusal(f'{APPROVALS}: entry {e!r} is not (run label, key, ruling ID {RULING_ID}...) with at most its cause added')
        k = (run_label(e[0]), e[1].strip())
        if is_label_key(k[1]) and len(e) == 4:
            raise Refusal(f'{APPROVALS}: entry {tuple(e)!r} names a label, which has no cause to check')
        if k in seen:
            raise Refusal(f'{APPROVALS}: {k[1]} of run {k[0]} is approved twice ({tuple(e)!r}; first {seen[k]!r})')
        seen[k] = tuple(e)
        if k[0] == run_label(label):
            out[k[1]] = (e[2].strip(), (e[3:] or ('',))[0].strip(), isinstance(e, Past))
    return out


def _config_dir():
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'config')


def file_entries(files, base=None):
    """The entries of the approvals files ``files`` ((path relative to ``base``, default exopipe/phase3/config, sha256), ...): each a
    CSV with the columns of one of APPROVALS_COLS, (run, key, ruling[, cause]) per row. Refusal when a file is absent, its sha256 is
    not the pinned one (an edit without its pin), its columns differ, or a row is not one non-empty string per column."""
    import hashlib
    out = []
    for rel, want in files or ():
        path = os.path.join(base or _config_dir(), rel)
        try:
            with open(path, 'rb') as f:
                raw = f.read()
        except OSError as e:
            raise Refusal(f'{APPROVALS}_FILES: {path} unreadable ({e}) - every switch refuses')
        got = hashlib.sha256(raw).hexdigest()
        if got != want:
            raise Refusal(f'{APPROVALS}_FILES: {path} has sha256 {got}, pinned {want} - the file changed without its pin; every '
                          f'switch refuses')
        rd = csv.reader(raw.decode('utf-8').splitlines())
        head = next(rd, None)
        if head not in APPROVALS_COLS:
            raise Refusal(f'{APPROVALS}_FILES: {path} columns {head}, not one of {APPROVALS_COLS}')
        for i, r in enumerate(rd, 2):
            if len(r) != len(head) or not all(x.strip() for x in r):
                raise Refusal(f'{APPROVALS}_FILES: {path} row {i} {r!r} is not one entry of {head}')
            out.append(tuple(r[:3] + r[3:][-1:]))         # the cause is the last column, the item is not an entry's
    return out


def entries():
    """Every approval entry of the configuration: catalog_conform.APPROVED_SERVED_REMOVALS and the rows of its files and of serve.
    SUBLST_REMOVALS_FILES (file_entries); those of a file or a ruling that serve.SERVED_REMOVALS_HISTORY names as Past."""
    from exopipe.phase3.config import CFG
    cc, past = CFG.catalog_conform, CFG.serve.SERVED_REMOVALS_HISTORY
    out = [Past(e) if is_entry(e) and e[2] in past else e for e in cc.APPROVED_SERVED_REMOVALS]
    for f in (*cc.APPROVED_SERVED_REMOVALS_FILES, *CFG.serve.SUBLST_REMOVALS_FILES):
        out += [Past(e) if f[0] in past else e for e in file_entries((f,))]
    return tuple(out)


def removal_reasons(run):
    """{cand_id: the rule that removed it} of the judge-again report of the version ``run`` (REASON_REPORT): of a row
    judged by several rules, the first in production's order (conform_check.JUDGE_AGAIN_ORDER - the rule that removes it).
    Refusal when the report is absent or lacks its columns, or names a rule outside the order."""
    from exopipe.phase3.lib.catalog import conform_check as CC
    path = os.path.join(run, REASON_REPORT)
    if not os.path.isfile(path):
        raise Refusal(f'served_removals_approved: {path} absent - the causes of the rows the version lost are read from the '
                      f'judge-again\'s removals')
    out = {}
    for r in _rows(path, ('rule', 'cand_id')):
        if r['rule'] not in CC.JUDGE_AGAIN_ORDER:
            raise Refusal(f'served_removals_approved: {path}: rule {r["rule"]!r} is not one of {CC.JUDGE_AGAIN_ORDER}')
        c = r['cand_id']
        if c and (c not in out or CC.JUDGE_AGAIN_ORDER.index(r['rule']) < CC.JUDGE_AGAIN_ORDER.index(out[c])):
            out[c] = r['rule']
    return out


def _queue_catalog(lay, name, cat, sources):
    """The catalog whose sources the served queue ``name`` names: ``cat`` (the layout's), and of a deep run's multiples chain
    retired.queue_catalog. The retirement is of the deep pages (serve.DEEP_RETIRED_PAGES): the 10-minute multi pages, whose
    catalogs have the same names, stay as they are."""
    return retired.queue_catalog(name, cat, sources) if lay is DEEP else cat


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


class Pages:
    """What the pages of a version (``state``: read_state) show: ``by`` {(page, band, cand_id): {page row}} and ``rows`` {(page, page
    row): {(band, cand_id)}}. A page is a catalog of the 10-minute run, or a main catalog of the deep run, with what the former
    multiples catalogs showed as a sample of it (retired.CATALOGS). A page row is one identity over its bands. A page shows the sources
    that its queue names; ``served``: every source of its catalog when that version holds no queue of it. A source without recorded
    members stands for itself, by its name."""

    def __init__(self, state, lay, served=False):
        self.by, self.rows, self.names = (collections.defaultdict(set) for _ in range(3))
        for name, own in lay.queues:
            cat, named = _queue_catalog(lay, name, own, state['sources']), state['queues'].get(name)
            if name in SAMPLE_QUEUES or (named is None and not (served and cat == own)):
                continue
            for (c, band, sid), s in state['sources'].items():
                if c == cat and (named is None or (sid, band) in named):
                    page = retired.CATALOGS.get(cat, cat) if lay is DEEP else cat
                    for m in s['members'] or {sid}:
                        self.by[(page, band, m)].add(s['identity'] or sid)
                        self.rows[(page, s['identity'] or sid)].add((band, m))
                        self.names[(page, band, m)].add(sid)


def stokes(page, cand_id):
    """The Stokes of a loss: the first letter of its page, or of a catalog row that no page showed, of its cand_id."""
    return page[:1] or next((x for x in cand_id if x in 'IV'), '')


def ruled(rules, cause, S):
    """(the configuration key of the rule behind ``cause``, the IDs of its ruling); no ID for a cause that is no rule of ``rules`` or
    whose rule stands in the configuration without a ruling (RULED)."""
    from exopipe.phase3.config import CFG
    key = rules.get(cause, '')
    key = key[S] if isinstance(key, dict) else key
    return key, (CFG.ruled(key) if key else None) or ()


Judged = collections.namedtuple('Judged', 'losses faults asks lines record')


def judge(served, new, cause, rules, approved, labels, lay=None):
    """The rule of the module text on what ``new`` (read_state) no longer shows of ``served``: Judged with ``losses`` [{LIST_COLS}], each
    with the cause that ``cause``(page, Stokes, band, cand_id) -> (cause, words) finds and its rule in ``rules``; ``faults`` [line], the
    losses without an approved one; ``asks`` [line], the labels "real" of ``labels`` (page_labels.labels) that wait for Gregg's word;
    ``lines`` and ``record``, the report. ``approved``: approvals()."""
    from exopipe.phase3.lib.catalog.grouping_stage import REAL_VERDICTS
    lay = lay or DEEP
    was, now = Pages(served, lay, served=True), Pages(new, lay)
    stays = {k for k, dets in was.rows.items() if any((k[0], *d) in now.by for d in dets)}
    lost = sorted(set(was.by) - set(now.by))
    rows = {c for f in lay.row_files for c in served['rows'][f] - new['rows'][f]} - {c for _page, _band, c in lost}
    losses, of_row, n = [], collections.defaultdict(collections.Counter), collections.defaultdict(lambda: collections.defaultdict(list))
    used = set()
    by_rule = collections.defaultdict(set)
    for page, band, c in lost + [('', ''.join(c.split('_')[3:4]), c) for c in sorted(rows)]:
        S, at = stokes(page, c), sorted(was.by.get((page, band, c), ()))
        what, why = cause(page, S, band, c)
        key, ids = ruled(rules, what, S)
        if not ids and approved.get(c, ('', ''))[1] == what != UNEXPLAINED:     # approved by name for this very cause, before the rule
            key, ids = 'approved by name', approved[c][:1]
            used.add(c)
        losses.append(dict(zip(LIST_COLS, (page, band, c, ' '.join(at), ' '.join(
            'stays' if (page, row) in stays else 'disappears' for row in at), what, why, key, ' '.join(ids)))))
        n[page or f'catalog, Stokes {S}'][what].append((c, *at))
        by_rule[(page or f'catalog, Stokes {S}', what)].add(f'{key or "no rule"}: {", ".join(ids) or "NO RULING"}')
        for row in at:
            of_row[(page, row)][what] += 1
    faults = [f'  {x["page"] or "on no page"} {x["page_row"]}: {x["cand_id"]} ({x["band"]}): {x["cause"]} - {x["why"]}'
              + (f' - {x["rule"]} stands in the configuration without a ruling' if x['rule'] else '') for x in losses if not x['ruling']]
    faults += [f'  {name}, a fixed sample, no longer names {j} ({band})' for name in SAMPLE_QUEUES
               for j, band in sorted(set(served['queues'].get(name, ())) - set(new['queues'].get(name, ())))]

    def words(k):
        return (f'{len(was.rows[k])} detections, lost: ' + ', '.join(f'{v} {what}' for what, v in of_row[k].most_common()))
    asks, fewer, soft = [], {}, set()
    for x in labels:
        near = None if x.beside is None else {row for *_, row in x.beside}
        on = [k for k in was.rows if k[0][:1] == x.stokes and (k[1] == x.row if x.row else near is None or k[1] in near)]
        gone, key = [k for k in on if k not in stays], label_key(x.journal, x.row or x.name)
        if x.verdict != 'real':
            soft |= {(*k, x.verdict) for k in gone if x.row and x.verdict in REAL_VERDICTS}
        elif gone and key in approved:
            used.add(key)
        elif gone:
            asks += [f'  {row} on page {page} disappears ({words((page, row))}). ' + (
                'Its label' if x.row else 'Within one beam of it lies a label without a page row' if near else
                'It could be the row of a label whose position no record gives,') + f' "real" ({x.journal}'
                + (f', stored as {x.name}' if x.name != row else '') + f'); the key of an approval: {key}' for page, row in gone]
        if x.verdict == 'real' and x.row:
            fewer.update({k: words(k) for k in on if k in stays and k in of_row})
    pages = {}
    for page, by in sorted(n.items()):
        touched = {k for k in of_row if k[0] == page}
        pages[page] = dict(detections=sum(map(len, by.values())), rows_that_disappear=len(touched - stays),
                           rows_that_stay=len(touched & stays), causes={
                               what: [len(xs), len({row for _c, *at in xs for row in at})]
                               for what, xs in sorted(by.items(), key=lambda x: -len(x[1]))})
    lines = []
    for page, x in pages.items():
        lines.append(f'{page}: {x["detections"]} detections lost' + (
            f'; {x["rows_that_disappear"]} page rows disappear, {x["rows_that_stay"]} stay with fewer detections'
            if page in {k[0] for k in was.rows} else ', which no page showed'))
        for what, (k, at) in x['causes'].items():
            lines.append(f'  {what}: {k} detections' + (f' of {at} page rows' if at else '') + f' ({"; ".join(sorted(by_rule[(page, what)]))})')
    lines += [f'labeled real, {row} on page {page} stays with fewer detections: {text}' for (page, row), text in sorted(fewer.items())]
    real = sorted(filter(is_label_key, used))
    lines += [f'labeled real, approved to leave: {k} ({approved[k][0]})' for k in real]
    lines += ['labeled lean-real or probably-real, the page row disappears: ' + ', '.join(
        f'{row} (page {page}, {v})' for page, row, v in sorted(soft))] if soft else []
    unused, causes = [k for k in sorted(approved) if k not in used and not approved[k][2]], {x['cand_id']: x['cause'] for x in losses}
    unused = dict(zip(unused, _unused(unused, approved, served, {c for *_, c in was.by}, labels, causes))) if unused else {}
    lines += [f'approval {k} ({approved[k][0]}) is unused: {why or NOTHING}' for k, why in unused.items()]
    past = {k for k, x in approved.items() if x[2]}
    lines += [f'{len(past)} entries of earlier rulings stand as history; {len(past & used)} of them are used here'] if past else []
    return Judged(losses, faults, asks, lines, dict(
        pages=pages, real_with_fewer={f'{page} {row}': text for (page, row), text in sorted(fewer.items())}, real_approved=real,
        lean_or_probably_real=[' '.join(x) for x in sorted(soft)], unused_approvals=list(unused),
        unmatched_approvals=[k for k, why in unused.items() if not why]))


NOTHING = 'nothing served has this name, neither a detection nor a label'


def _unused(keys, approved, served, shown, labels, causes):
    """[why it approves nothing in this comparison] of the entries ``keys`` of ``approved``; '' for one that matches nothing of the version
    ``served`` (read_state): no detection of its pages (``shown``) or catalog, and no label of its journals, on a page row or not
    (``labels``, else a line of the journal: one retracted since, or parked). A source key matches nothing: a source needs no entry.
    ``causes``: {lost cand_id: cause}."""
    from exopipe.phase3.lib.serve import journals
    known, names = shown.union(*served['rows'].values()), {label_key(x.journal, x.row or x.name) for x in labels}

    def why(key):
        if is_label_key(key):
            journal, sid = key.split(':', 1)
            there = key in names or any(json.loads(x).get('source_id') == sid for x in sum(journals._files(served['run'], journal), []))
            return 'no label "real" of that name would lose its page row' if there else ''
        if key in causes:
            return f'the cause found for this loss is {causes[key]}, the entry records {approved[key][1] or "none"}'
        return 'the new version still shows it' if key in known else ''
    return [why(k) for k in keys]


def refusal(got):
    """'' or why ``got`` (judge) refuses the switch, with every loss and label concerned."""
    return '\n'.join(filter(None, (
        got.faults and f'{len(got.faults)} losses without an approved rule of the pipeline as their cause. That is a fault of the code or a '
        'missing file, for us to repair, not a question to Gregg:\n' + '\n'.join(got.faults),
        got.asks and f'{len(got.asks)} page rows with the label "real" would disappear. That needs Gregg\'s word: an entry (run label, '
        f'key, ruling ID) of {APPROVALS}:\n' + '\n'.join(got.asks))))


def answer(got, run, served_run, more=()):
    """The seal check's answer on ``got`` (judge) for the version ``run``: (True, detail), and the list of the losses written beside the
    version (LIST_FILE); Refusal when it refuses (refusal). ``more``: further lines of the report."""
    why = refusal(got)
    if why:
        raise Refusal('\n'.join([f'served_removals_approved: the version {run} against {served_run}: {why}', *got.lines, *more,
                                 'not sealed, not switched']))
    path = os.path.join(os.path.dirname(os.path.abspath(run)), LIST_FILE)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, LIST_COLS)
        w.writeheader()
        w.writerows(got.losses)
    n = len(got.record['real_with_fewer'])
    return True, (f'against {served_run}: {len(got.losses)} detections lost, each by an approved rule of the pipeline ({LIST_FILE}): '
                  + ('; '.join(f'{page}: {x["detections"]}, {x["rows_that_disappear"]} rows disappear' for page, x in
                               got.record['pages'].items()) or 'none') + '; no page row labeled real disappears without an approval, '
                  + (f'{n} stay with fewer detections (named in the note "served removals" of this unit)' if n else 'none stays with fewer detections'))


def dry_form(got, more, served_run):
    """[line] of what the switch would say of ``got`` (judge). An entry that matches nothing refuses here alone."""
    why, none = refusal(got), got.record['unmatched_approvals']
    what = [f'the switch REFUSES: {why}'] if why else []
    what += [f'the dry form REFUSES: {len(none)} entries of {APPROVALS} match nothing: {", ".join(none)}. Correct the name, or mark an entry '
             'that has done its work as history (serve.SERVED_REMOVALS_HISTORY)'] if none else []
    return [f'served removals against {served_run}: ' + ('\n'.join(what) or 'the switch passes this check'), *got.lines, *more]


def places(run):
    """{cand_id: (cell, ra, dec, in the catalog)} of the detections in the catalog of ``run`` and in its removal record: the cell (LST,
    date, band, Stokes) and the place (deg) where the search found it, peak_ra and peak_dec once the position fit wrote them."""
    out = {}
    for name in (ROW_FILES[0], REMOVED_FILE):
        p = os.path.join(run, name)
        for r in _rows(p, PLACE_COLS) if os.path.isfile(p) else ():
            at = [r.get(f'peak_{k}') or r[k] for k in ('ra', 'dec')]
            try:
                at = [float(x) for x in at]
            except ValueError:
                at = [float('nan')] * 2
            if r['cand_id'] and not all(map(math.isfinite, at)):
                raise Refusal(f'served removals: {p}: {r["cand_id"]} has no position - it cannot be followed')
            if r['cand_id']:
                out.setdefault(r['cand_id'], (tuple(r[k] for k in PLACE_COLS[1:5]), *at, name == ROW_FILES[0]))
    return out


def followed(served, new):
    """(``new`` (read_state) with the served names of its detections, {served cand_id: its name in the new version; None: not found, and
    another detection has its name}).
    The names of a cell hold while each served detection of the catalog that has one in the new version is at its place there. Else the
    cell was searched again: a served detection is then the one new detection of its cell at the same place (SAME_PLACE_ARCMIN), one of
    the new catalog before a removed one, and none when two are; the other new ones of the cell are named NEW + their name."""
    from exopipe.phase3.core.astrometry import sep_arcmin
    was, now = places(served['run']), places(new['run'])

    def one(c, n):
        return sep_arcmin(*was[c][1:3], *now[n][1:3]) <= SAME_PLACE_ARCMIN
    same = {c for c in was if c in now and one(c, c)}
    again = {was[c][0] for c in was if c not in same and (c in now or was[c][3])}
    if not again:
        return new, {}
    free, names = collections.defaultdict(list), {}
    for n in now:
        if n not in same and now[n][0] in again:
            free[now[n][0]].append(n)
    for c in sorted((c for c in was if c not in same and was[c][0] in again), key=lambda c: not was[c][3]):
        at = [n for n in free[was[c][0]] if one(c, n)]
        at = [n for n in at if now[n][3]] or at
        names[c] = at[0] if len(at) == 1 else None if c in now else c
        if len(at) == 1:
            free[was[c][0]].remove(at[0])
    back = {n: NEW + n for ns in free.values() for n in ns}
    back.update({n: c for c, n in names.items() if n in now})

    def t(ids):
        return {back.get(n, n) for n in ids}
    return dict(new, rows={k: t(v) for k, v in new['rows'].items()}, sources={
        k: dict(v, members=frozenset(t(v['members']))) for k, v in new['sources'].items()}), names


def deep_causes(served, new, run, names=None):
    """``cause`` of judge for the deep run: why the new version ``run`` (``new``) no longer shows a detection of ``served``. In this
    order: the new catalog holds it, and the builder's record names the test for single detections that took it off the page, with
    values that agree (SinglesTests); the judge-again removed it (removal_reasons); only the former multiples chain showed it, below
    serve.DEEP_RETIRED_SNR_FLOOR; the served version's own catalog step had removed it from the catalog before, when that chain still
    showed it (REMOVED_FILE). A record is read when a loss asks for it, under the name that the detection has there (``names``, followed)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.catalog.tests_per_instant import reason_kind
    tests, once = SinglesTests(run), functools.lru_cache(None)
    judged = once(lambda: removal_reasons(run))
    chain = {(S, m): v for (S, _band, _sid), u in retired.united(served['sources']).items() for m, v in u['snr'].items()}
    before = once(lambda: {r['cand_id']: r['removal_reason'] for r in _rows(os.path.join(served['run'], REMOVED_FILE), (
        'cand_id', 'removal_reason'))} if served['removed'] else {})

    def cause(_page, S, _band, c):
        n = (names or {}).get(c, c)
        its = f' as {n}' if n not in (c, None) else ''
        if c in new['rows']['master_catalog.csv']:
            what, why, ok = tests.named(S, n)
            return what if ok else UNEXPLAINED, f'in the new catalog{its}, on no page: {why}'
        if n in judged():
            return judged()[n], f'the judge-again ({REASON_REPORT}){its and f", {its[1:]}"}'
        if c not in served['rows']['master_catalog.csv'] and retired.applies():
            snr = chain.get((S, c))
            if snr is not None and abs(snr) < CFG.serve.DEEP_RETIRED_SNR_FLOOR:
                return FORMER_CHAIN, f'S/N {snr:+.2f}'
            if c in before():
                return KINDS.get(reason_kind(before()[c], 'deep')[0], UNEXPLAINED), f'removed from the catalog before: {before()[c]}'
        return UNEXPLAINED, 'no record of the version names it'
    return cause


def deep_judge(served, new, run, approved):
    """judge for the deep version ``run``, with its causes and the labels of the served run."""
    from exopipe.phase3.lib.serve import journals, page_labels
    new, names = followed(served, new)
    return judge(served, new, deep_causes(served, new, run, names), RULES, approved,
                 page_labels.labels(served['run'], journals.deep_catalogs, journals.deep_positions))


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


def gate(U, served_run, entries, label):
    """The seal check of the deep switch (module text): a callable(run) -> (True, detail), or Refusal. ``served_run``: the run U serves
    now (versions.served(U).run; None when it serves none: passed only when U does not exist, served_state); ``entries``: entries();
    ``label``: the deep run. The report is left on the callable: ``lines`` and ``record``."""
    def check(run):
        approved, st = approvals(entries, label), served_state(U, served_run)
        if st is None:
            return True, f'{U} does not exist: a first publish, nothing served can disappear'
        if retired.applies():
            ok, what = retired.leftovers(run)
            if not ok:
                raise Refusal(f'served_removals_approved: the version {run}: {what} - the multiples pages are retired '
                              f'(catalog_grouping.MULTIPLES_RULE): not sealed, not switched')
        got = deep_judge(st, read_state(run), run, approved)
        check.lines, check.record = got.lines, got.record
        return answer(got, run, served_run)
    check.lines, check.record = [], {}
    return check
