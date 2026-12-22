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
source of the fork that the new main page does not show leaves the main page as well as the retired page, and none moves to
the main page: it was there. What a reader loses of it is judged for the served-removals gate (split; served_removals.assess),
each source of the fork once: the fork's tier catalog and the pages' view of it hold the same source under two keys (united). A
main page SHOWS a source of its catalog that its queue names (Shown). By its detections (classify):
  'main'    a source that the main page of its Stokes shows in the same band holds at least one of them: it stays, under that
            source's name, whatever its own was (a source without a recorded detection: under its own name). A detection of it
            that no source on the page holds is a LOST DETECTION: at serve.DEEP_RETIRED_SNR_FLOOR (7 sigma) or more, or without
            a measured S/N, the gate refuses it as a row until an approval names its cand_id; below, it leaves by the ruling.
  'below'   none is on the page, and every one is below the floor: Gregg's "dropping <7-sigma is fine". Not refused.
  'other'   none is on the page, and one is at the floor or above, or has no measured S/N: the gate refuses the source until an
            approval names it.
Every renamed source, every lost detection and every source that leaves is named in the gate's report (report), which also
counts the rows of the served main pages, of both samples, that stay and that leave (page_rows: a row is one identity over its
bands), and an old link is answered with where its source was when the page was retired (placements, registry_pages), from the
same judgement.

THE WAY BACK is two steps, printed by the publish (rollback): the Python call versions.switch names the version served
before again (no command does; the labels posted since then stay on the version left), and `serve --tier deep --run <run>
--stages restore-pages` (deep.restore_stage) registers the former entries of the retired pages and of their main pages, which
register._retire keeps in retired_pages.json. The first is possible while retention keeps that version
(serve.RUN_VERSIONS_KEEP).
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
    """[the steps that take a deep publish back to ``prev``, the version it replaced] (module text): the second one only
    when that version holds the retired pages' products."""
    return [f'the Python call versions.switch({plan.U!r}, versions.Version({prev.root!r}, {prev.vid!r}, {prev.name!r})) '
            f'of exopipe.phase3.lib.serve (no command does it; the labels posted since this publish stay on the version left)'
            ] + ([f'exopipe3 serve --tier deep --run {plan.label} --stages restore-pages'] if applies(plan.parity)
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


def page_rows(served, now):
    """{Stokes: {sample: [rows that stay, rows that leave]}} of the served main pages (read_state) over both their samples
    (module text): a row is one identity over its bands (without an identity: its name), in the sample 'main', 'multiples' or
    'both'; it stays when the new main pages ``now`` (Shown) show one of its detections."""
    out = {}
    for ST in STOKES:
        rows = {}
        for sample, cat, name in (('main', ST, f'queue_p3s3_{ST}.txt'), ('multiples', f'{ST}_multi', f'queue_p3s3_{ST}_multi.txt')):
            named = served['queues'].get(name, ())
            for (c, band, sid), s in served['sources'].items():
                if c == cat and (sid, band) in named:
                    r = rows.setdefault(s['identity'] or sid, [set(), False])
                    r[0].add(sample)
                    r[1] = r[1] or bool(now.names(ST, band, sid, s['members']))
        out[ST] = {k: [0, 0] for k in ('both', 'main', 'multiples')}
        for samples, stays in rows.values():
            out[ST]['both' if len(samples) > 1 else min(samples)][0 if stays else 1] += 1
    return out


def _at_floor(snr, floor):
    """True for a detection the ruling does not drop: at the floor or above, or without a measured S/N."""
    return snr is None or abs(snr) >= floor


def _sigma(v):
    return 'no S/N' if v is None else f'{v:+.2f} sigma'


def _named(u):
    """The detections of ``u`` (united) with their S/N."""
    return ', '.join(f'{m} {_sigma(u["snr"].get(m))}' for m in sorted(u['members'])) or 'no recorded detection'


def classify(key, u, now, floor):
    """('main' | 'below' | 'other', its names on the page, words) of the fork's source ``key`` ((Stokes, band, source_id):
    ``u`` of united) on the main pages ``now`` (Shown): module text."""
    names = now.names(*key, u['members'])
    vals = [u['snr'].get(c) for c in u['members']]
    known = [abs(v) for v in vals if v is not None]
    words = (f'{len(vals)} detections' + (f', highest |S/N| {max(known):.2f}' if known else '')
             + (f', {len(vals) - len(known)} without an S/N' if len(known) < len(vals) else ''))
    if names:
        return 'main', names, words
    if key in now.sources:
        words += f'; the page\'s source of the name {key[2]} holds none of them'
    return 'below' if vals and not any(_at_floor(v, floor) for v in vals) else 'other', names, words


def split(result, served, new):
    """Judge the losses of the retired pages in ``result`` (served_removals.compare) by the module text, each source of the
    fork once (united; its other keys under 'also': an approval of any of them approves it):
    - 'sources' keeps the fork's sources of 'other'; 'queues' the chain entries of such a source, and the entry of a source
      that is served nowhere and that the new page does not name;
    - 'rows' refuses, beside the lost rows of served_removals.ROW_FILES, each lost detection of a source of 'main' at the
      floor or above (or without an S/N), whether only the fork showed it, the served catalog had removed it before, or the
      new catalog holds it in no source on the page: its value is the fork's catalog directories that showed it;
    - 'n_sources' counts each source once; a source of 'other' says under 'why' which detections the chain showed, and the
      ones of them that the new catalog holds in no source on the page;
    - result['retired'] = {'main', 'below', 'other': [{'key', 'keys' (that one and its others), 'words', 'page', 'names'}],
      'lost': [{'cand_id', 'snr', 'key', 'band', 'names', 'how', 'refused'}] (the detections of a source of 'main' or 'below'
      that no source on the page holds), 'n_chain': sources of 'main' in the multiples chain, 'queues': entries covered,
      'rows': page_rows}."""
    from exopipe.phase3.lib.serve import served_removals as SR
    S = _CFG().serve
    floor, now, old = S.DEEP_RETIRED_SNR_FLOOR, Shown(new), united(served['sources'])
    subdir = {cat: sub for cat, sub, _ in SR.SOURCE_DIRS}
    rows, in_new, was = result['rows'], new['rows']['master_catalog.csv'], served['rows']['master_catalog.csv']
    lost, fork = {s['key']: s for s in result['sources']}, {subdir[c] for c in CATALOGS}
    for m in [m for m, files in rows.items() if set(files) <= fork]:
        del rows[m]                                     # compare: only the fork showed it - judged below, with its source
    got = {'main': [], 'below': [], 'other': [], 'lost': [], 'n_chain': 0, 'queues': 0, 'rows': page_rows(served, now)}
    kind, keys, gone, sources = {}, {}, [], [s for s in result['sources'] if s['catalog'] not in CATALOGS]
    for (ST, band, sid), u in sorted(old.items()):
        ks = [SR.source_key(c, band, sid) for c in u['cats']]
        k, names, words = classify((ST, band, sid), u, now, floor)
        kind[(ST, band, sid)] = k
        keys.update(dict.fromkeys(ks, ks))
        got[k].append({'key': ks[0], 'keys': ks, 'words': words, 'page': f'p{S.PAGES[("deep", ST)]["port"]}', 'names': names})
        got['n_chain'] += any((n, band) in now.chain[ST] for n in names)
        if k == 'other':
            ls, held = [lost[x] for x in ks], sorted(u['members'] & in_new)
            sources.append(dict(ls[0], also=ks[1:], members=sorted(u['members']),
                                members_gone=sorted(set().union(*(x['members_gone'] for x in ls))),
                                why=f'the former multiples chain showed {_named(u)} ({words})'
                                    + (f'; the new catalog holds {", ".join(held)}, in no source on the page' if held else '')))
            continue
        for m in sorted(m for m in u['members'] if (ST, band, m) not in now.by):
            if k == 'main' and _at_floor(u['snr'].get(m), floor) and m not in rows:
                rows[m] = [subdir[c] for c in u['cats']]
            gone.append({'cand_id': m, 'snr': u['snr'].get(m), 'key': ks[0], 'band': band, 'names': names, 'how':
                         'the new catalog holds it, in no source on the page' if m in in_new else
                         'its row left the catalog' if m in was else
                         'removed from the served catalog before' if m in served.get('removed', ()) else
                         'only the former multiples chain showed it'})
    got['lost'] = [dict(x, refused=x['cand_id'] in rows) for x in gone]
    result['removed_before'] = {m: ks for m, ks in result['removed_before'].items() if m not in rows}
    result['n_source_only'] = SR._source_only(rows)
    queues = []
    for q in result['queues']:
        cat, band, sid = SR.key_parts(q['key'])
        k = kind.get((CATALOGS.get(cat), band, sid))
        if cat not in CATALOGS or k == 'other' or (k is None and (sid, band) not in now.page[CATALOGS[cat]]):
            queues.append(dict(q, also=keys.get(q['key'], [q['key']])[1:]))
        else:
            got['queues'] += 1                          # its page left; the source is on the main page, or the ruling covers it
    result['sources'], result['queues'], result['retired'] = sources, queues, got
    result['n_sources'] -= sum(len(u['cats']) - 1 for u in old.values())
    return result


def report(got):
    """The lines of served_removals.report for result['retired'] (split): the counts by source and by page row, then by name
    every renamed source, every lost detection and every source that leaves by the ruling (those of 'other' are named with the
    lost sources)."""
    if not got:
        return []
    floor = _CFG().serve.DEEP_RETIRED_SNR_FLOOR
    n = {k: len(got[k]) for k in ('main', 'below', 'other')}
    lost = [x for x in got['lost'] if x['names']]
    high = sum(x['refused'] for x in lost)
    renamed = [x for x in got['main'] if x['names'] != [x['key'].split(':', 1)[1]]]
    out = [f'  former multiples chain (the retired pages, and the "multiples chain" sample of the main pages before this '
           f'version): {sum(n.values())} sources, each counted once per Stokes, band and name; {n["main"]} '
           f'stay on the main pages ({got["n_chain"]} of them in the multiples chain sample, {n["main"] - got["n_chain"]} '
           f'outside it; {len(renamed)} under another name); {n["below"]} leave with every detection below {floor:g} sigma '
           f'(Gregg 2026-10-27: "dropping <7-sigma is fine"); {n["other"]} leave with one at {floor:g} sigma or more, or '
           f'without an S/N (refused unless approved); {got["queues"]} entries of the former multiples queues covered with them',
           f'  of the {n["main"]} sources that stay, {len({x["key"] for x in lost})} lose {len(lost)} detections: {high} '
           f'refused unless approved ({floor:g} sigma or more, without an S/N, or a lost catalog row) and {len(lost) - high} '
           f'below {floor:g} sigma, which leave by the ruling']
    for ST, rows in got['rows'].items():
        stay, leave = map(sum, zip(*rows.values()))
        out.append(f'  page p{_CFG().serve.PAGES[("deep", ST)]["port"]}, its rows (one per identity over its bands, both samples '
                   f'of the served page): {stay + leave}; {stay} stay (one of their detections is on the new page) and {leave} '
                   'leave; ' + ', '.join('{}: {} stay, {} leave'.format(w, *rows[k]) for k, w in (
                       ('both', 'in both samples'), ('main', 'main chain only'), ('multiples', 'multiples chain only'))))
    out += [f'  former multiples chain, renamed: {x["key"]} is on page {x["page"]} as {", ".join(x["names"])}' for x in renamed]
    out += [f'  former multiples chain, lost detection: {x["cand_id"]} ({_sigma(x["snr"])}, {x["band"]}) of {x["key"]}'
            + (f', on the page as {", ".join(x["names"])}' if x['names'] else '') + f': {x["how"]}; '
            + ('refused unless approved' if x['refused'] else f'below {floor:g} sigma, leaves by the ruling')
            for x in got['lost']]
    out += [f'  former multiples chain, below {floor:g} sigma: {x["key"]} leaves ({x["words"]})' for x in got['below']]
    return out


def snr_of(r):
    """The S/N of a member row (det_snr, signed in Stokes V); None when the column or a finite value is absent."""
    try:
        v = float(r.get('det_snr') or '')
    except ValueError:
        return None
    return v if math.isfinite(v) else None
