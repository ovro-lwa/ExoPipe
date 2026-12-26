"""The retirement of the deep multiples pages (p8772 Stokes V, p8773 Stokes I) under the one multiples rule.

Gregg 2026-10-27 (ledger R-GREGG-20261027-HUB-BOTH-LISTENERS-MULTIPLES-CHAIN-FORCED-EVERY-TIER): "there is no need for a
"multiples" page on the hub. Instead, the multi-integration sample within each page should be relabeled as "multiples chain"
and include the full list of multiples that went through the second chain (no sigma-stack)", and "Which ever approach is
taken (e.g. dropping <7-sigma is fine), let's be consistent". Under catalog_grouping.MULTIPLES_RULE 'one-rule' the catalog
runs no multiples fork (lib/catalog/deep_chain._fork_one), so a deep publish that is not a parity serve:

- has no multiples page: serve.DEEP_RETIRED_PAGES names each retired page and the main page that takes its place
  (plan.make: not in the plan; its registry entry leaves at the registration, register.prepare retire=, and the two-port
  server answers an old link with a page naming the successor, two_port.retired_reply);
- writes the multiples chain of each main page from the one rule (chain_queue): judgements/queue_p3s3_<S>_multi.txt names
  every queued source of the main page whose survivors row carries the grouping's flag `multiple`, all of them in the main
  page's own catalog, so no second catalog directory is served (serve.PAGES mchain_catalog is dropped); from then on it is a
  queue of the main catalog for the served-removals gate too (queue_catalog);
- carries nothing of the fork over (retire_fork): the snapshot is a clone of the work directory, itself cloned from the
  served version, so the fork's catalogs, views, queues, pages inputs and page indexes are removed from the snapshot, file
  by file; leftovers() names what is still there (the seal refuses on it).

THE FORMER MULTIPLES CHAIN is the retired page AND one of the two samples of the main page: its "multiples chain" sample read
the same queue and view (serve.PAGES mchain_queue, mchain_catalog) beside the page's own catalog, the "main chain". So a
detection that only the fork showed leaves the main page as well as the retired page, and none moves to the main page: it was
there. The served-removals gate judges it as shown by the main page (served_removals.Pages); one below
serve.DEEP_RETIRED_SNR_FLOOR (7 sigma) leaves by this rule, Gregg's "dropping <7-sigma is fine" (served_removals.deep_causes). An
old link is answered with where its source was when the page was retired (placements, registry_pages): a main page SHOWS a source
of its catalog that its queue names (Shown), and the link names each one that holds a detection of the old source.

THE WAY BACK is two commands, printed by the publish (rollback): `serve --tier deep --run <run> --switch-to <version id>`
(deep.switch_to) names the version served before again, with the labels posted since then, and `--stages restore-pages`
(deep.restore_stage) registers the former entries of the retired pages and of their main pages, which register._retire keeps
in retired_pages.json. The first is possible while retention keeps that version (serve.RUN_VERSIONS_KEEP).
"""
import csv
import glob
import math
import os
import time

from exopipe.phase3.core import placement
from exopipe.phase3.core.record import Refusal

FORK_SETS = ('fwb', 'fsb')              # the fork's tier catalogs source_catalogs_<S>_<set>
STOKES = ('V', 'I')
# catalogs of served_removals.SOURCE_DIRS that only the fork wrote: name -> the main catalog (Stokes) in their place
CATALOGS = {**{f'{S}_{t}': S for S in STOKES for t in FORK_SETS}, **{f'{S}_multi': S for S in STOKES}}
CHAIN_QUEUES = {f'queue_p3s3_{S}_multi.txt': S for S in STOKES}
FLAG = {**dict.fromkeys(('1', '1.0', 'True', 'true'), True), **dict.fromkeys(('0', '0.0', 'False', 'false'), False)}
_SURVIVORS = '_sources_survivors.csv'


def _CFG():
    from exopipe.phase3.config import CFG
    return CFG


def applies(parity=False):
    """True when a deep publish retires the multiples pages: the one multiples rule, and not a parity serve (which
    reproduces production's pages, the fork's among them)."""
    return not parity and _CFG().catalog_grouping.MULTIPLES_RULE == 'one-rule'


def is_multiple(row, what):
    """The one rule's flag `multiple` of ``row`` (a survivors row, a row of the grouping table); ``what`` names its file.
    Refusal when the column is absent and for a value that is neither true nor false (a blank flag is not "no multiple")."""
    if row.get('multiple') is None:
        raise Refusal(f'multiples chain: {what} has no column multiple - built without the one multiples rule '
                      f'(catalog_grouping.MULTIPLES_RULE), REFUSED')
    v = str(row['multiple']).strip()
    if v not in FLAG:
        raise Refusal(f'multiples chain: {what} holds the flag multiple {row["multiple"]!r}, neither 1 nor 0, REFUSED')
    return FLAG[v]


def queue_catalog(name, cat, sources):
    """The catalog whose sources the served queue ``name`` names (served_removals.QUEUES says ``cat``): once ``sources``
    (read_state) hold nothing of the fork of its Stokes, the multiples chain is a queue of the main catalog."""
    ST = CHAIN_QUEUES.get(name)
    return cat if ST is None or any(CATALOGS.get(k[0]) == ST for k in sources) else ST


def chain_queue(U, ST, files, ids, write=True):
    """THE MULTIPLES CHAIN of the main page of Stokes ``ST``: the page ids of ``ids`` (its queue, in queue order) whose
    survivors row (source_id, band) in ``files`` ({name: rows}, views.deep_stokes_view) carries the one rule's flag
    `multiple`. Returns (path, [page ids]); ``write``: through a temporary file placed at judgements/
    queue_p3s3_<ST>_multi.txt (core/placement.atomic). An empty chain is written as an empty chain (its page reads it).
    Refuses when a survivors file lacks the column or holds a flag that cannot be read (is_multiple; a catalog built without
    the grouping: its flag is production's per-band count, not the one rule) and when a flagged source is in no queue entry
    (the chain would be short of a multiple the page serves)."""
    flagged = set()
    for name, rows in sorted(files.items()):
        if not name.endswith(_SURVIVORS):
            continue
        for r in rows:
            if is_multiple(r, f'{name} of {U}'):
                flagged.add((r['source_id'], r['band']))
    out, seen = [], set()
    for i in ids:
        parts = i.split()[0].rsplit('_', 3) if i.startswith('J') else ()
        if len(parts) == 4 and (parts[0], parts[3]) in flagged:
            out.append(i.split()[0])
            seen.add((parts[0], parts[3]))
    miss = sorted(flagged - seen)
    if miss:
        raise Refusal(f'multiples chain {ST}: {len(miss)} multiples of the main catalog are in no entry of its queue, '
                      f'e.g. {miss[0][0]} ({miss[0][1]}) - the chain would not be the full list, REFUSED')
    dst = os.path.join(U, 'judgements', f'queue_p3s3_{ST}_multi.txt')
    if write:
        S = _CFG().serve
        placement.sweep([dst])                  # a killed earlier write's temporary file
        with placement.atomic(dst) as tmp, open(tmp, 'w') as f:
            f.write('\n'.join([S.QUEUE_HEADERS['deep_multi'][0].format(S=ST), S.QUEUE_HEADERS['deep_chain']] + out) + '\n')
    return dst, out


def unwritten_chains(U, singles):
    """The Stokes whose main page this publish does not build (``singles``: those it builds) while the run ``U`` holds no
    multiples chain of the one rule for it (chain_queue): its page would go on naming the fork's chain, whose catalogs are
    removed (retire_fork)."""
    out = []
    for ST in STOKES:
        p = os.path.join(U, 'judgements', f'queue_p3s3_{ST}_multi.txt')
        if ST not in singles and not (os.path.isfile(p) and _CFG().serve.QUEUE_HEADERS['deep_chain'] in
                                      open(p).read().split('\n')):
            out.append(ST)
    return out


def fork_files(U):
    """The files and directories of the run ``U`` that only the multiples fork (or its pages) wrote and a page reads."""
    out = []
    for ST in STOKES:
        out += [os.path.join(U, 'views', f'source_catalogs_{ST}_multi')]
        for t in FORK_SETS:
            out += [os.path.join(U, f'source_catalogs_{ST}_{t}'),
                    os.path.join(U, 'judgements', f'queue_p3s3_{ST}_{t}_raw.txt'),
                    os.path.join(U, 'source_catalogs', f'pages_input_{ST}_{t}.csv')]
            out += sorted(glob.glob(os.path.join(glob.escape(U), 'source_catalogs', f'*_pages_index_{ST}_{t}.csv')))
    return [p for p in out if os.path.lexists(p)]


def rollback(plan, prev):
    """[the commands that take a deep publish back to ``prev``, the version it replaced] (module text): the second one only
    when that version holds the retired pages' products."""
    cmd = f'exopipe3 serve --tier deep --run {plan.label}'
    return [f'{cmd} --switch-to {prev.vid}'] + ([f'{cmd} --stages restore-pages'] if applies(plan.parity)
                                                and fork_files(prev.run) else [])


def leftovers(R):
    """(ok, detail): the seal check - the version ``R`` holds no product of the fork (fork_files)."""
    left = fork_files(R)
    return not left, ('no product of the retired multiples fork' if not left else
                      f'{len(left)} products of the retired multiples fork are in the version, e.g. '
                      f'{", ".join(os.path.relpath(p, R) for p in left[:3])}')


def retire_fork(U):
    """Remove fork_files(U) from the snapshot ``U``, a file at a time (no recursive delete: a directory that holds anything
    but plain files refuses before anything is removed). REFUSES when a path resolves outside U (views._own_dir: a link into
    the served version is never followed). Returns the paths removed, relative to U."""
    from exopipe.phase3.lib.serve import views
    todo = fork_files(U)
    files, dirs = [], []
    for p in todo:
        views._own_dir(p, U)
        if os.path.isdir(p) and not os.path.islink(p):
            for e in sorted(os.scandir(p), key=lambda e: e.name):
                if not e.is_file(follow_symlinks=False):
                    raise Refusal(f'retire the multiples pages: {e.path} is not a plain file - nothing removed, REFUSED')
                files.append(e.path)
            dirs.append(p)
        else:
            files.append(p)
    for p in files:
        os.remove(p)
    for p in dirs:
        os.rmdir(p)
    return [os.path.relpath(p, U) for p in todo]


def drop(sources, queues):
    """``sources`` and ``queues`` of served_removals.read_state without what only the fork wrote: the dry form's reading of a
    work directory, as the publish's views stage leaves the snapshot."""
    return ({k: v for k, v in sources.items() if k[0] not in CATALOGS},
            {n: q for n, q in queues.items() if n not in CHAIN_QUEUES})


def positions(U):
    """{(Stokes, band, source_id): [RA deg, Dec deg]} of the retired pages' catalogs in the run ``U`` (their survivors rows),
    read before retire_fork removes them: for the old links of the pages (placements)."""
    out = {}
    for _key, c in _pages():
        for p in sorted(glob.glob(os.path.join(glob.escape(os.path.join(U, c['catalog'])), f'*{_SURVIVORS}'))):
            with open(p, newline='') as f:
                for r in csv.DictReader(f):
                    if r.get('ra') and r.get('dec'):
                        out[(c['stokes'], os.path.basename(p)[:-len(_SURVIVORS)], r['source_id'])] = [float(r['ra']),
                                                                                                      float(r['dec'])]
    return out


def _pages():
    """[(retired page key, its serve.PAGES entry)]."""
    S = _CFG().serve
    return [(k, S.PAGES[('deep', k)]) for k in S.DEEP_RETIRED_PAGES]


def registry_pages(plan, pages, sources=None):
    """The retired pages ``pages`` (plan.retired: Plan pages) as register.prepare's ``retire`` takes them: id, successor's id,
    the ports old links name, the words, the run, and where each of its sources is in the version now registered (``sources``:
    placements), with that date ('as_of': a later publish may move or rename a source)."""
    S = _CFG().serve
    out, day = [], time.strftime('%Y-%m-%d', time.gmtime())
    for pg in pages:
        succ = next(p for p in plan.all_pages if p.key == S.DEEP_RETIRED_PAGES[pg.key])
        srcs = dict((sources or {}).get(pg.key) or {})
        text = (f'The deep Stokes {pg.stokes} multiples page was retired. Its sources were also the "multiples chain" sample of '
                f'page p{succ.port} until then; that sample now holds only the multiples of the one multiples rule.')
        if srcs:
            at = [on for x in srcs.values() for on in x['bands'].values()]
            chain, page = sum(bool(on['chain']) for on in at), sum(bool(on['page'] and not on['chain']) for on in at)
            text += (f' On {day}, of the {len(at)} sources of the retired page (one per name and band), {chain} were still in '
                     f'that sample, {page} were on page p{succ.port} outside it, and {len(at) - chain - page} were no longer on '
                     f'page p{succ.port}.')
        out.append({'id': f'p{pg.port}', 'successor': f'p{succ.port}',
                    'legacy_ports': [x for x in (pg.port, pg.twin) if x], 'text': text, 'was': plan.run_name,
                    'sources': srcs, 'as_of': day if srcs else None})
    return out


def retiring(plan, keys, sources=None):
    """register.prepare's ``retire`` for a registration of the pages ``keys``: the pages of plan.retired whose main page is one
    of them (registry_pages). The page of a main page that is not registered now (refused) stays as it is registered, until a
    serve registers that main page."""
    succ = _CFG().serve.DEEP_RETIRED_PAGES
    return registry_pages(plan, [pg for pg in getattr(plan, 'retired', None) or [] if succ[pg.key] in keys], sources)


class Shown:
    """What the main pages of ``state`` (served_removals.read_state) show: the sources of its main catalogs that the page's
    queue names - all of them on the page, those its multiples chain names also in that sample."""

    def __init__(self, state):
        q = state['queues']
        self.page = {ST: set(q.get(f'queue_p3s3_{ST}.txt', ())) for ST in STOKES}
        self.chain = {ST: set(q.get(name, ())) for name, ST in CHAIN_QUEUES.items()}
        self.sources = {k for k in state['sources'] if k[0] in STOKES and (k[2], k[1]) in self.page[k[0]]}
        self.by = {}                    # (Stokes, band, cand_id) -> the source_ids on the page that hold it
        for ST, band, sid in sorted(self.sources):
            for m in state['sources'][(ST, band, sid)]['members']:
                self.by.setdefault((ST, band, m), []).append(sid)

    def names(self, ST, band, sid, members):
        """The source_ids on the page that hold one of ``members``; of a source without a member its own, if it is there."""
        if not members:
            return [sid] if (ST, band, sid) in self.sources else []
        return sorted({n for m in members for n in self.by.get((ST, band, m), ())})

    def placement(self, ST, band, sid, members):
        """{'chain': its names (names) in the multiples chain, 'page': those on the page outside it}."""
        out = {'chain': [], 'page': []}
        for n in self.names(ST, band, sid, members):
            out['chain' if (n, band) in self.chain[ST] else 'page'].append(n)
        return out


def united(sources):
    """The sources of the fork among ``sources`` (read_state), each once: {(Stokes, band, source_id): {'members', 'snr'
    {cand_id: S/N, the larger |S/N| of its catalogs; None: none measured}, 'cats': [its catalogs, the page's view first]}}."""
    out = {}
    for (cat, band, sid), s in sorted(sources.items(), key=lambda x: (not x[0][0].endswith('_multi'), x[0])):
        if cat not in CATALOGS:
            continue
        u = out.setdefault((CATALOGS[cat], band, sid), {'members': frozenset(), 'snr': {}, 'cats': []})
        u['members'] |= s['members']
        u['cats'].append(cat)
        for m, v in s['snr'].items():
            if u['snr'].get(m) is None or (v is not None and abs(v) > abs(u['snr'][m])):
                u['snr'][m] = v
    return out


def placements(before, pos, state):
    """{retired page key: {source_id: {'ra', 'dec' (absent without a position), 'bands': {band: Shown.placement}}}}: the
    fork's sources among ``before`` (read_state's sources of the run before retire_fork), with their positions ``pos``
    (positions), on the main pages of ``state`` - register_pages' ``retired_sources``."""
    key, now, out = {c['stokes']: k for k, c in _pages()}, Shown(state), {k: {} for k, _ in _pages()}
    for (ST, band, sid), u in sorted(united(before).items()):
        s = out[key[ST]].setdefault(sid, {'bands': {}})
        s['bands'][band] = now.placement(ST, band, sid, u['members'])
        if 'ra' not in s and (ST, band, sid) in pos:
            s['ra'], s['dec'] = pos[(ST, band, sid)]
    return out


def snr_of(r):
    """The S/N of a member row (det_snr, signed in Stokes V); None when the column or a finite value is absent."""
    try:
        v = float(r.get('det_snr') or '')
    except ValueError:
        return None
    return v if math.isfinite(v) else None
