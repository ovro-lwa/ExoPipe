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
  page's own catalog, so no second catalog directory is served (serve.PAGES mchain_catalog is dropped);
- carries nothing of the fork over (retire_fork): the snapshot is a clone of the work directory, itself cloned from the
  served version, so the fork's catalogs, views, queues, pages inputs and page indexes are removed from the snapshot, file
  by file; leftovers() names what is still there (the seal refuses on it).

What a reader of the retired pages loses is classified for the served-removals gate (classify; served_removals.compare):
  'main'    the source is on the main page of its Stokes in the same band: under its own source_id, or as a source that
            holds at least one of its members. Not a loss.
  'below'   every member's |S/N| is below serve.DEEP_RETIRED_SNR_FLOOR (7): Gregg's "dropping <7-sigma is fine". Counted, not
            refused.
  'other'   everything else (a member at 7 sigma or more that the main catalog does not serve, or a member without a
            measured S/N): the gate refuses it until an approval names it.
"""
import csv
import glob
import math
import os

from exopipe.phase3.core import placement
from exopipe.phase3.core.record import Refusal

FORK_SETS = ('fwb', 'fsb')              # the fork's tier catalogs source_catalogs_<S>_<set>
STOKES = ('V', 'I')
# catalogs of served_removals.SOURCE_DIRS that only the fork wrote: name -> the main catalog (Stokes) in their place
CATALOGS = {**{f'{S}_{t}': S for S in STOKES for t in FORK_SETS}, **{f'{S}_multi': S for S in STOKES}}
CHAIN_QUEUES = {f'queue_p3s3_{S}_multi.txt': S for S in STOKES}


def _CFG():
    from exopipe.phase3.config import CFG
    return CFG


def applies(parity=False):
    """True when a deep publish retires the multiples pages: the one multiples rule, and not a parity serve (which
    reproduces production's pages, the fork's among them)."""
    return not parity and _CFG().catalog_grouping.MULTIPLES_RULE == 'one-rule'


def chain_queue(U, ST, files, ids, write=True):
    """THE MULTIPLES CHAIN of the main page of Stokes ``ST``: the page ids of ``ids`` (its queue, in queue order) whose
    survivors row (source_id, band) in ``files`` ({name: rows}, views.deep_stokes_view) carries the one rule's flag
    `multiple`. Returns (path, [page ids]); ``write``: through a temporary file placed at judgements/
    queue_p3s3_<ST>_multi.txt (core/placement.atomic). An empty chain is written as an empty chain (its page reads it).
    Refuses when a survivors file lacks the column (a catalog built without the grouping: its flag is production's per-band
    count, not the one rule) and when a flagged source is in no queue entry (the chain would be short of a multiple the page
    serves)."""
    flagged = set()
    for name, rows in sorted(files.items()):
        if not name.endswith('_sources_survivors.csv'):
            continue
        for r in rows:
            if 'multiple' not in r:
                raise Refusal(f'multiples chain {ST}: {name} of {U} has no column multiple - built without the one '
                              f'multiples rule (catalog_grouping.MULTIPLES_RULE), REFUSED')
            if str(r['multiple']).strip() in ('1', '1.0', 'True', 'true'):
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


def sources_of(U):
    """{retired page key: {source id: [RA deg, Dec deg]}} of the retired pages' catalogs in the run ``U`` (its survivors
    rows; a source in several bands: its first row in band order), read before retire_fork removes them: what an old link of the
    page is answered with (registry_pages)."""
    out = {}
    for key, c in _pages():
        srcs = {}
        for p in sorted(glob.glob(os.path.join(glob.escape(os.path.join(U, c['catalog'])), '*_sources_survivors.csv'))):
            with open(p, newline='') as f:
                for r in csv.DictReader(f):
                    if r.get('ra') and r.get('dec'):
                        srcs.setdefault(r['source_id'], [float(r['ra']), float(r['dec'])])
        out[key] = srcs
    return out


def _pages():
    """[(retired page key, its serve.PAGES entry)]."""
    S = _CFG().serve
    return [(k, S.PAGES[('deep', k)]) for k in S.DEEP_RETIRED_PAGES]


def registry_pages(plan, pages, sources=None):
    """The retired pages ``pages`` (plan.retired: Plan pages) as register.prepare's ``retire`` takes them: id, successor's id,
    the ports old links name, the words, the run and {source id: [RA, Dec]} (sources_of)."""
    S = _CFG().serve
    out = []
    for pg in pages:
        succ = next(p for p in plan.all_pages if p.key == S.DEEP_RETIRED_PAGES[pg.key])
        out.append({'id': f'p{pg.port}', 'successor': f'p{succ.port}',
                    'legacy_ports': [x for x in (pg.port, pg.twin) if x],
                    'text': f'The deep Stokes {pg.stokes} multiples page was retired: every multiple is on page p{succ.port}, '
                            f'in its "multiples chain" sample.',
                    'was': plan.run_name, 'sources': dict((sources or {}).get(pg.key) or {})})
    return out


def main_members(new):
    """{(Stokes, band, cand_id): [source_id]} of the main catalogs of ``new`` (read_state)."""
    out = {}
    for (cat, band, sid), s in new['sources'].items():
        if cat in STOKES:
            for c in s['members']:
                out.setdefault((cat, band, c), []).append(sid)
    return out


def classify(cat, band, sid, source, new, by_member, floor=None):
    """('main' | 'below' | 'other', words) for the source ``source`` (read_state: its 'members' and 'snr' {cand_id: S/N or
    None}) of the retired catalog ``cat``, against the new version's main catalogs (module text). ``by_member``:
    main_members(new)."""
    floor = _CFG().serve.DEEP_RETIRED_SNR_FLOOR if floor is None else floor
    main = CATALOGS[cat]
    if (main, band, sid) in new['sources']:
        return 'main', f'as {main}/{band}:{sid}'
    on = sorted({x for c in source['members'] for x in by_member.get((main, band, c), ())})
    if on:
        return 'main', 'as ' + ', '.join(f'{main}/{band}:{x}' for x in on)
    snr = source.get('snr') or {}
    vals = [snr.get(c) for c in source['members']]
    if vals and all(v is not None and abs(v) < floor for v in vals):
        return 'below', f'{len(vals)} members, highest |S/N| {max(abs(v) for v in vals):.2f}'
    known = [abs(v) for v in vals if v is not None]
    return 'other', (f'{len(vals)} members, highest |S/N| {max(known):.2f}' if known else f'{len(vals)} members, no S/N')


def split(result, served, new):
    """Move out of ``result`` (served_removals.compare: 'sources', 'queues') the losses of the retired catalogs and chain
    queues that are no loss ('main') or that the ruling covers ('below'), and record them: result['retired'] = {'main': [...],
    'below': [...], 'other': [...], 'queues': n, 'main_short': sources of 'main' that the main catalog serves without some of
    their members at the floor or above, 'members_short': those members}, each source with its class' words. What stays in
    'sources' and 'queues' is refused unless approved, as any other loss."""
    by, floor = main_members(new), _CFG().serve.DEEP_RETIRED_SNR_FLOOR
    got = {'main': [], 'below': [], 'other': [], 'queues': 0, 'main_short': 0, 'members_short': 0}
    kind, sources = {}, []
    for s in result['sources']:
        if s['catalog'] not in CATALOGS:
            sources.append(s)
            continue
        src = served['sources'][(s['catalog'], s['band'], s['source_id'])]
        k, words = classify(s['catalog'], s['band'], s['source_id'], src, new, by, floor)
        if k == 'main':
            snr = src.get('snr') or {}
            short = sum(1 for c in src['members'] if (CATALOGS[s['catalog']], s['band'], c) not in by
                        and (snr.get(c) is None or abs(snr[c]) >= floor))
            got['main_short'] += short > 0
            got['members_short'] += short
        kind[s['key']] = k
        got[k].append({'key': s['key'], 'words': words})
        if k == 'other':
            sources.append(s)
    queues = []
    for q in result['queues']:
        ST = CHAIN_QUEUES.get(q['queue'])
        if ST is None:
            queues.append(q)
            continue
        cat, _, rest = q['key'].partition('/')
        band, _, sid = rest.partition(':')
        if kind.get(q['key']) in ('main', 'below') or (cat, band, sid) not in served['sources'] and \
                (ST, band, sid) in new['sources']:
            got['queues'] += 1                  # its page left; the source is served, or the ruling covers it
        else:
            queues.append(q)
    result['sources'], result['queues'], result['retired'] = sources, queues, got
    return result


def report(got):
    """The lines of served_removals.report for result['retired'] (split)."""
    if not got:
        return []
    floor = _CFG().serve.DEEP_RETIRED_SNR_FLOOR
    out = [f'  retired multiples pages ({", ".join(sorted(CATALOGS))}): {len(got["main"])} of their sources are on the main '
           f'pages; {len(got["below"])} leave with every member below {floor:g} sigma (Gregg 2026-10-27: "dropping '
           f'<7-sigma is fine"); {len(got["other"])} leave for another reason (refused unless approved); {got["queues"]} '
           f'entries of the former multiples queues covered with them']
    if got['main_short']:
        out.append(f'  of the sources on the main pages, {got["main_short"]} are there without {got["members_short"]} of '
                   f'their members on the retired page that have {floor:g} sigma or more (or no S/N) and that the main '
                   f'catalog does not serve')
    out += [f'  retired, below {floor:g} sigma: {x["key"]} ({x["words"]})' for x in got['below']]
    return out


def snr_of(r):
    """The S/N of a member row (det_snr, signed in Stokes V); None when the column or a finite value is absent."""
    try:
        v = float(r.get('det_snr') or '')
    except ValueError:
        return None
    return v if math.isfinite(v) else None
