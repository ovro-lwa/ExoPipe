"""Content tests of the product classes `exopipe3 serve` writes (spec serve.md 6). Each test reads the product's CONTENT and
is read-only (verify may run it on production files). Registered with @content_test; core/validate discovers this module.

  served_queue       nonempty, protocol, sections, fork_equal, chain_equal
  served_view        stokes_equals_catalogue, unique_keys, complete, review_dir_page, tier_rules
  judgement_journal  parses_append_only, carry_consistent, copies_repeat_their_line, hold_rule
  hub_page           registry_matches (review hub registry.json / index.html), greenlit_only (inspection hub index.html)
  served_page        live, same_process, sources_listed      (record <out>/_records/serve/pages/<tier>_<port>.json; a page
                     registered on the two-port server or one with a server of its own)
  page_registration  entries_registered, one_change          (record of the ONE registration of a serve)
  tenmin_page_context  sidecar_per_panel, no_orphan_sidecars  (the served 10-minute run; page_context_tenmin.py's sidecars)
  bright_source_filter  arrays_consistent, parents_current   (bright_source_filter_precompute.py's npz)
  scintillation_index  table_matches_definition, run_own_hours  (scintillation_index.csv + .json)
  snapshot_page_context  frame_counts_match_members, frames_admitted, sidecar_per_panel  (a snapshot review copy;
                     page_context_snapshot.py's frame counts and sidecars; every served frame admitted by its search)
  snapshot_forced_page_context  frame_counts_pointer, sidecar_per_panel  (a snapshot forced-photometry run;
                     page_context_snapshot.py --served-from VIEW: the pointer to its view and every panel's sidecar from it)
  detections_index   manifest_current, folders_cover_catalogs, records_current  (<run>/page_index/manifest.json;
                     build_detections_index.py)
  stopped_page       not_listening                           (record of `serve --stop`)
  sublst_cumulative  merge_invariants, figures, served_tests_c_d
  review_copy        byte_copy, no_excluded_rows
  exclusion_check    gate_passed
A test that does not apply to the given file (e.g. fork_equal on a sub-LST queue) passes with detail 'n/a: ...'.
"""
import ast
import csv
import glob
import gzip
import json
import os
import re
import subprocess
import tempfile
from collections import Counter, defaultdict

from exopipe.phase3.core.validate import content_test
from exopipe.phase3.lib.serve import queues

WB = ('Red', 'Green', 'Blue', 'Full')


def _S():
    from exopipe.phase3.config import CFG
    return CFG.serve


def _rows(p):
    with open(p, newline='') as f:
        return list(csv.DictReader(f))


def _body(r):
    """sublst_reserve_test_served.py:34 - every column but review_dir / stokes; an absent column, '' and 'None' are one
    'no value' (ledger SUBLST-RESERVE-23H-SERVED-TEST-FIX)."""
    return frozenset((k, v) for k, v in r.items() if k not in ('review_dir', 'stokes') and v not in (None, '', 'None'))


# =====================================================================================================================
# served_queue
# =====================================================================================================================
_QNAME = re.compile(r'^queue_p3s3_(?P<x>[A-Za-z0-9_]+)\.txt$')


def _queue_kind(path):
    """(U, kind, S, K): kind tier|stokes|multi|other for <U>/judgements/queue_p3s3_<X>.txt."""
    U = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    m = _QNAME.match(os.path.basename(path))
    if not m:
        return U, 'other', None, None
    x = m['x']
    if x in ('V', 'I'):
        return U, 'stokes', x, None
    if re.match(r'^[VI]_multi$', x):
        return U, 'multi', x[0], None
    if re.match(r'^[VI]_(wb|sb)$', x):
        return U, 'tier', x[0], x
    return U, 'other', x[:1], x


def _is_deep_fork_run(U, S_):
    return any(os.path.isdir(f'{U}/source_catalogs_{S_}_{ft}') for ft in _S().DEEP_FORK_TIERS)


def _run_tier(U):
    """'sublst' for a sub-LST run (Run_SLST*, or one carrying pertie_detections.csv), else 'deep'."""
    b = os.path.basename(os.path.normpath(U))
    return 'sublst' if (b.startswith('Run_SLST') or os.path.exists(os.path.join(U, 'pertie_detections.csv'))) else 'deep'


def _parse(path):
    """[(kind, text)] lines: ('hdr', line) for '#' lines, ('id', line) for id lines."""
    out = []
    with open(path) as f:
        for l in f:
            l = l.rstrip('\n')
            if not l.strip():
                continue
            out.append(('hdr' if l.startswith('#') else 'id', l))
    return out


def _is_chain(lines):
    """True for the multiples chain the one rule writes for a main deep page (lib/serve/retired.chain_queue)."""
    return ('hdr', _S().QUEUE_HEADERS['deep_chain']) in lines


@content_test('served_queue')
def nonempty(path, **ctx):
    """At least one id line starting 'J' (G1; p3s3_serve_stokes.sh:57). The multiples chain of a main page (_is_chain) may
    be empty: the page is served without a multiple."""
    lines = _parse(path)
    n = sum(1 for k, l in lines if k == 'id' and l.startswith('J'))
    if _is_chain(lines):
        return True, n, f'{n} ids in the multiples chain of a main page'
    return n > 0, n, f'{n} id lines' if n else 'no line starting J (empty queue: never served)'


_SEC_CACHE = {}


def _stokes_queue_sections():
    """The section lines p3s3_stokes_queue.py writes (its SEC dict, read from the in-place source with ast)."""
    if 'v' not in _SEC_CACHE:
        try:
            from exopipe.phase3.lib.serve import scripts
            tree = ast.parse(open(scripts.path('stokes_queue')).read())
            val = None
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign) and any(getattr(t, 'id', None) == 'SEC' for t in node.targets):
                    val = ast.literal_eval(node.value)
            _SEC_CACHE['v'] = set(val.values()) if isinstance(val, dict) else None
        except Exception:
            _SEC_CACHE['v'] = None
    return _SEC_CACHE['v']


def _known_selection_lines():
    S = _S()
    H = S.QUEUE_HEADERS
    known = set(H['deep_tier'][1:4]) | set(H['sublst_tier'][1:3]) | {H['sublst_multiples']}
    for ft in S.DEEP_FORK_TIERS:
        T = ft[1:].upper()
        known |= {H['deep_multi'][1].format(T=T), H['deep_multi'][2].format(T=T)}
    known.add(H['deep_chain'])
    sec = _stokes_queue_sections()
    if sec:
        known |= sec
    return known, sec is not None


def _name_patterns():
    H = _S().QUEUE_HEADERS
    pats = []
    for t in (H['deep_tier'][0], H['sublst_tier'][0], H['deep_multi'][0], '# queue_name: p3s3_{S}_deep'):
        rx = re.escape(t)
        for f in ('K', 'S', 'lsts'):
            rx = rx.replace(re.escape('{' + f + '}'), '.+')
        pats.append(re.compile('^' + rx + '$'))
    return pats


@content_test('served_queue')
def protocol(path, **ctx):
    """First line '# queue_name: ...' (a sub-LST multi-integration extract starts at its MULTI-INTEGRATION section line,
    sublst_cumulative.sh:79); every other '#' line is '# tiers: ...' or a known section line (QUEUE_HEADERS and the
    sections of p3s3_stokes_queue.py); no id line twice."""
    lines = _parse(path)
    if not lines:
        return False, 0, 'empty file'
    U, kind, S_, K = _queue_kind(path)
    first = lines[0][1]
    marker = _S().QUEUE_HEADERS['sublst_multi_marker']
    known, have_sec = _known_selection_lines()
    bad = []
    if first.startswith('# queue_name: '):
        if not any(p.match(first) for p in _name_patterns()):
            bad.append(f'queue_name not one serve writes: {first[:80]}')
        rest = lines[1:]
    elif kind == 'multi' and first.startswith(marker):
        rest = lines
    else:
        return False, None, f'first line is not "# queue_name: ...": {first[:80]}'
    for k, l in rest:
        if k != 'hdr':
            continue
        if l.startswith('# tiers: '):
            continue
        if l.startswith('# selection: '):
            if l not in known and (have_sec or not re.search(r'MULTI-|SINGLE|MARGINAL|RECOVERED', l.upper())):
                bad.append(f'unknown section line: {l[:90]}')
            continue
        bad.append(f'unexpected header line: {l[:80]}')
    ids = Counter(l for k, l in lines if k == 'id')
    dup = [i for i, c in ids.items() if c > 1]
    if dup:
        bad.append(f'{len(dup)} ids listed twice, e.g. {dup[0]}')
    return not bad, len(ids), '; '.join(bad[:3]) if bad else f'{len(ids)} ids, protocol ok'


def _pages_input_files(U, kind, S_, K):
    if kind == 'tier':
        return [f'{U}/source_catalogs/pages_input_{K}.csv']
    if kind == 'stokes':
        return [f'{U}/source_catalogs/pages_input_{S_}_{t}.csv' for t in ('wb', 'sb')]
    if kind == 'multi':
        if _is_deep_fork_run(U, S_):
            return [f'{U}/source_catalogs/pages_input_{S_}_{ft}.csv' for ft in _S().DEEP_FORK_TIERS]
        return [f'{U}/source_catalogs/pages_input_{S_}_{t}.csv' for t in _S().SUBLST_TIERS]
    return []


def _section_of(line):
    u = line.upper()
    if 'MARGINAL' in u:
        return 'marginal'
    if line.startswith('# selection: RECOVERED'):
        return 'recovered'
    if 'MULTI-EPOCH' in u or 'MULTI-INTEGRATION' in u:
        return 'multi'
    if 'SINGLE' in u:
        return 'single'
    return 'other'


@content_test('served_queue')
def sections(path, **ctx):
    """Ids of a multi section have n_det >= MULTI_MIN_NDET in the pages input, ids of a single section fewer (missing row
    = 1, as the launchers' nd.get(i, 1)); marginal ids (label 'marginal') only in the marginal section, which is last.
    A 10-minute queue of the one multiples rule (queues.one_rule): the multi section holds the multiples of that rule with two
    windows on the main page (queues.sublst_multiples) and no other id, and every one of them is in the queue; two windows in one band
    (n_det of the pages input, sublst_build.recount) and no multiple contradict each other."""
    S = _S()
    U, kind, S_, K = _queue_kind(path)
    files = [p for p in _pages_input_files(U, kind, S_, K) if os.path.exists(p)]
    if kind == 'other':
        return True, None, 'n/a: not a queue serve writes'
    deep = (ctx.get('tier') or _run_tier(U)) == 'deep'
    if not files:
        return False, None, f'no pages input for {os.path.basename(path)} ({", ".join(_pages_input_files(U, kind, S_, K))})'
    nd, lab = {}, {}
    for p in files:
        for r in _rows(p):
            pid = f"{r['_sid']}_{r['lst']}_{r['date']}_{r['band']}"
            nd[pid] = int(float(r.get('n_det') or 1))
            lab[pid] = r.get('label') or ''
    cur, order, bad = 'single', [], []
    flagged = None
    if not deep and kind in ('tier', 'stokes', 'multi') and queues.one_rule(U, S_):
        flagged = set()
        for x in ([K] if K else [f'{S_}_{t}' for t in S.SUBLST_TIERS]):
            flagged |= queues.sublst_multiples(U, x)
        have = {(i.rsplit('_', 3)[0], i.rsplit('_', 3)[-1]) for k, l in _parse(path) if k == 'id' for i in l.split()[:1]}
        bad += [f'the multiple {s} ({b}) is not in the queue' for s, b in sorted(flagged - have)[:3]]
    first = True
    for k, l in _parse(path):
        if k == 'hdr':
            if l.startswith('# selection:'):
                cur = _section_of(l)
                if not order or order[-1] != cur:
                    order.append(cur)
            continue
        if first and kind == 'multi' and not order:
            cur = 'multi'
        first = False
        i = l.split()[0]
        n = nd.get(i, 1)
        mult = n >= S.MULTI_MIN_NDET if flagged is None else (i.rsplit('_', 3)[0], i.rsplit('_', 3)[-1]) in flagged
        why = f'n_det {n}' + ('' if flagged is None else f', {"a" if mult else "no"} multiple of the one multiples rule')
        if cur == 'multi' and not mult:
            bad.append(f'{i} in a multi section with {why}')
        elif cur == 'single' and (mult or n >= S.MULTI_MIN_NDET):
            bad.append(f'{i} in a single section with {why}')
        if deep and lab.get(i) == S.MARGINAL_LABEL and cur != 'marginal' and kind in ('tier', 'stokes'):
            bad.append(f'{i} is labelled marginal but sits in the {cur} section')
        if cur == 'marginal' and lab.get(i) != S.MARGINAL_LABEL:
            bad.append(f'{i} in the marginal section without the marginal label')
    if 'marginal' in order and order[-1] != 'marginal' and not (order[-1] == 'recovered' and order[-2:-1] == ['marginal']):
        bad.append(f'marginal section not last ({order})')
    return not bad, len(bad), '; '.join(bad[:3]) if bad else f'sections {order} consistent with the pages input'


@content_test('served_queue')
def fork_equal(path, **ctx):
    """Deep *_multi.txt: the (J-name, band) set of the queue equals the fork catalogues' survivors set and is not empty
    (multiples_fork.py:640-654; ALL_ files skipped as there)."""
    U, kind, S_, K = _queue_kind(path)
    if kind != 'multi' or not _is_deep_fork_run(U, S_):
        return True, None, 'n/a: not a deep fork multiples queue'
    qs = {tuple(l.strip().rsplit('_', 3)[i] for i in (0, 3)) for k, l in _parse(path) if k == 'id'}
    cs = set()
    for ft in _S().DEEP_FORK_TIERS:
        for sp in glob.glob(f'{U}/source_catalogs_{S_}_{ft}/*_sources_survivors.csv'):
            if 'ALL_' in sp:
                continue
            cs |= {(r['source_id'], r['band']) for r in _rows(sp)}
    ok = qs == cs and len(qs) > 0
    return ok, len(qs), (f'queue {len(qs)} sources = fork catalogues {len(cs)}' if ok else
                         f'queue {len(qs)}, fork catalogues {len(cs)}; only in queue {len(qs - cs)}, only in catalogues '
                         f'{len(cs - qs)}, e.g. {sorted(qs ^ cs)[:3]}')


@content_test('served_queue')
def chain_equal(path, **ctx):
    """A main deep page's multiples chain names exactly the ids of the page's queue, in its order, whose (J-name, band) is a
    multiple in the grouping's own table grouping_<S>/detections.csv (lib/catalog/grouping_stage), and every multiple of the
    table is among them. The one exception, in a version with added nights: a multiple none of whose detections of that band is
    served because an earlier verdict removed each of them (overlay_deep.held). The table, not the catalog the chain was written
    from (retired.chain_queue): a flag lost between the two fails here. Under the one multiples rule a deep
    queue_p3s3_<S>_multi.txt of a run without the fork is such a chain, and fails without its header line; a table that is
    missing or empty, or a flag that cannot be read, fails too."""
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.catalog import grouping_stage
    from exopipe.phase3.lib.pages import overlay_deep
    from exopipe.phase3.lib.serve import common, retired
    U, kind, S_, K = _queue_kind(path)
    lines = _parse(path)
    if not _is_chain(lines):
        if kind == 'multi' and retired.applies() and (ctx.get('tier') or _run_tier(U)) == 'deep' and not _is_deep_fork_run(U, S_):
            return False, None, (f'the multiples chain of the deep Stokes {S_} page without its header line '
                                 f'{_S().QUEUE_HEADERS["deep_chain"]!r}: not written by the one multiples rule')
        return True, None, 'n/a: not the multiples chain of a main deep page'
    table, flag, mixed, dets = f'{U}/grouping_{S_}/{grouping_stage.DETECTIONS}', {}, set(), {}
    rel = os.path.relpath(table, U)
    if not os.path.isfile(table):
        return False, None, f'no grouping table {rel}: the chain cannot be checked'
    try:
        for r in _rows(table):
            if not (r.get('identity_name') and r.get('band')):
                return False, None, f'{rel} has a row without an identity_name or a band: the chain cannot be checked'
            k, m = (r['identity_name'], r['band']), retired.is_multiple(r, rel)
            if flag.setdefault(k, m) != m:
                mixed.add(k)
            dets.setdefault(k, set()).add(r.get('cand_id'))
        before = set(overlay_deep.held(U))
    except Refusal as e:
        return False, None, str(e)
    if not flag:
        return False, None, f'{rel} is empty: the chain cannot be checked'
    if mixed:
        return False, None, f'{rel} calls {len(mixed)} sources both multiple and not, e.g. {sorted(mixed)[:3]}'

    def key(i):
        p = i.split()[0].rsplit('_', 3)
        return (p[0], p[-1])
    page = common.queue_ids(f'{U}/judgements/queue_p3s3_{S_}.txt')
    out = [i for i in page if key(i) not in flag]
    if out:
        return False, len(page), f'{len(out)} ids of the page\'s queue are not in {rel}, e.g. {out[:3]}'
    got, want = [l for k, l in lines if k == 'id'], [i for i in page if flag[key(i)]]
    short = {k for k, m in flag.items() if m} - {key(i) for i in want}
    waits = {k for k in short if dets[k] <= before}
    short -= waits
    if got == want and not short:
        return True, len(got), (f'{len(got)} ids = the multiples of {rel}, in queue order' + (
            f'; {len(waits)} more, e.g. {sorted(waits)[:3]}, on no page: every detection removed by an earlier verdict, which '
            f'stands until the next all-nights pass ({overlay_deep.HELD})' if waits else ''))
    g, w = set(got), set(want)
    return False, len(got), (f'chain {len(got)} ids, multiples on the page by {rel} {len(want)}: only in the chain {len(g - w)}, '
                             f'missing {len(w - g)}' + (', the same ids in another order or twice' if g == w and got != want else '')
                             + f'; multiples of the table that the page\'s queue does not name {len(short)}, e.g. '
                             f'{sorted(g ^ w)[:3] or sorted(short)[:3]}')


# =====================================================================================================================
# served_view
# =====================================================================================================================
_VNAME = re.compile(r'^source_catalogs_(?P<S>[VI])(?P<multi>_multi)?$')


def _view_kind(path, ctx):
    """(U, S, kind single|multi, tier deep|sublst, tiers) of a view directory."""
    d = os.path.abspath(path.rstrip('/'))
    m = _VNAME.match(os.path.basename(d))
    if not m:
        return None
    parent = os.path.dirname(d)
    U = os.path.dirname(parent) if os.path.basename(parent) == 'views' else parent
    S_ = m['S']
    multi = bool(m['multi'])
    tier = ctx.get('tier') or ('deep' if os.path.basename(parent) == 'views' else _run_tier(U))
    if multi and tier == 'deep':
        tiers = _S().DEEP_FORK_TIERS
    elif tier == 'deep':
        tiers = _S().DEEP_SINGLES_TIERS
    else:
        tiers = _S().SUBLST_TIERS
    return U, S_, 'multi' if multi else 'single', tier, tiers


def _tier_survivors(U, S_, tiers):
    out = []
    for t in tiers:
        for p in glob.glob(f'{U}/source_catalogs_{S_}_{t}/*_sources_survivors.csv'):
            if 'ALL_' not in p:
                out.extend(_rows(p))
    return out


def _view_rows(path):
    out = []
    for p in sorted(glob.glob(os.path.join(path, '*_sources_survivors.csv'))):
        out.append((p, _rows(p)))
    return out


@content_test('served_view')
def stokes_equals_catalogue(path, **ctx):
    """Every survivors row equals (all columns but review_dir / stokes) a row of its own Stokes' tier catalogue and of no
    other Stokes (sublst_reserve_test_served.py:63-80, D1)."""
    vk = _view_kind(path, ctx)
    if vk is None:
        return False, None, f'not a view directory: {path}'
    U, S_, kind, tier, tiers = vk
    cat = {X: defaultdict(set) for X in 'VI'}
    for X in 'VI':
        for r in _tier_survivors(U, X, tiers):
            cat[X][(r['source_id'], r['band'])].add(_body(r))
    n = wrong = 0
    ex = []
    for p, rr in _view_rows(path):
        for r in rr:
            n += 1
            k = (r['source_id'], r['band'])
            st = {x for x in 'VI' if _body(r) in cat[x].get(k, ())}
            if st != {S_}:
                wrong += 1
                if len(ex) < 3:
                    ex.append(f'{k} in {sorted(st) or "no catalogue"}')
    return wrong == 0, wrong, (f'{n} rows equal a {S_} tier row ({"/".join(tiers)})' if not wrong else
                               f'{wrong} of {n} rows equal no {S_} row of the tier catalogues ({"/".join(tiers)}), '
                               f'e.g. {"; ".join(ex)}')


@content_test('served_view')
def unique_keys(path, **ctx):
    """No (source_id, band) twice in a survivors file (D2)."""
    dup, n = [], 0
    for p, rr in _view_rows(path):
        kc = Counter((r['source_id'], r['band']) for r in rr)
        n += len(rr)
        dup += [(os.path.basename(p), k) for k, c in kc.items() if c > 1]
    return not dup, len(dup), f'{n} rows, keys unique' if not dup else f'{len(dup)} keys twice, e.g. {dup[0]}'


def _multi_queue_keys(U, S_, tier):
    q = f'{U}/judgements/queue_p3s3_{S_}_multi.txt'
    if not os.path.exists(q):
        return None
    ids = [l.strip() for l in open(q) if l.startswith('J')]
    if tier == 'deep':
        return {(i.rsplit('_', 3)[0], i.rsplit('_', 3)[3]) for i in ids}, 'key'
    return {i.split('_')[0] for i in ids}, 'jname'


@content_test('served_view')
def complete(path, **ctx):
    """Singles view: every survivors row of the view's tier catalogues is in the view exactly once (sublst_serve.sh:93;
    D4). Multi view: every queued source's row is in the view exactly once."""
    vk = _view_kind(path, ctx)
    if vk is None:
        return False, None, f'not a view directory: {path}'
    U, S_, kind, tier, tiers = vk
    vc = Counter((r['source_id'], r['band']) for p, rr in _view_rows(path) for r in rr)
    if kind == 'single':
        want = {(r['source_id'], r['band']) for r in _tier_survivors(U, S_, tiers)}
    else:
        qk = _multi_queue_keys(U, S_, tier)
        if qk is None:
            return False, None, f'no multi queue for {path}'
        keys, how = qk
        if how == 'key':
            want = keys
        else:
            sv = f'{U}/source_catalogs_{S_}'
            want = {(r['source_id'], r['band']) for p, rr in _view_rows(sv) for r in rr if r['source_id'] in keys}
    miss = sorted(k for k in want if vc.get(k, 0) != 1)
    return not miss, len(miss), (f'{len(want)} expected rows, each once' if not miss else
                                 f'{len(miss)} of {len(want)} expected rows not exactly once in the view, e.g. {miss[:3]}')


@content_test('served_view')
def review_dir_page(path, **ctx):
    """review_dir is empty or a page directory under the run that holds PNGs and whose page id carries the row's J-name
    and band (sublst_reserve_test_served.py:76-78, 119-121); sub-LST pages live under candidates/<Stokes>/."""
    vk = _view_kind(path, ctx)
    if vk is None:
        return False, None, f'not a view directory: {path}'
    U, S_, kind, tier, tiers = vk
    bad, n, cache = [], 0, {}
    for p, rr in _view_rows(path):
        for r in rr:
            rd = r.get('review_dir', '')
            if not rd:
                continue
            n += 1
            if rd not in cache:
                d = os.path.join(U, rd)
                try:
                    cache[rd] = any(x.endswith('.png') for x in os.listdir(d))
                except OSError:
                    cache[rd] = False
            pid = rd.rstrip('/').rsplit('/', 1)[-1]
            why = None
            if not rd.startswith('candidates/'):
                why = 'not under candidates/'
            elif tier == 'sublst' and not rd.startswith(f'candidates/{S_}/'):
                why = f'not a Stokes-{S_} page'
            elif not cache[rd]:
                why = 'no PNG'
            elif pid.split('_')[0] != r['source_id'] or pid.rsplit('_', 1)[-1] != r['band']:
                why = "page id does not carry the row's J-name and band"
            if why:
                bad.append(f"{r['source_id']} {r['band']} {rd}: {why}")
    return not bad, len(bad), f'{n} links to page directories with PNGs' if not bad else f'{len(bad)} bad links, e.g. {bad[:2]}'


@content_test('served_view')
def tier_rules(path, **ctx):
    """Sub-LST views: every row's best detection and every member pass tier rules 3 and 4 (phase3_tier_rules, in place;
    sublst_reserve_test_served.py:43-62); LSTs in SUBLST_SERVED_TEST_OLD_LSTS reported apart, not failed.
    Tier rule 3 as the deep-omission rule applies it to the short tiers (R-GREGG-20261024-DEEP-OMISSION-DESIGN-APPROVED-AND-
    10MIN-HOLD-RELEASED: for every propagating gate, the tier's own rms and rate tests - "pass both = keep"; R-GREGG-20261104-
    DEEP-OMISSION-SHORT-TIERS-ANSWERS: "no need to veto shorter timescales if longer timescales fail QA"): a detection of a
    (LST, band, night, Stokes) cell the deep search refused passes rule 3 only when the build's own deep-omission record
    (tenmin_removals.BuildOmission of the view's run: the decision table its deep_omission_summary.txt names, the copy
    deep_omission.csv with that sha256 and the pin ctx 'omission_sha256' when given) holds KEEP for the cell, every decision
    row of it, judging the refusal the pin names (its gate among the row's gates, the row's tag at or after the pin's attempt
    and within a day: lib/catalog/wraps/omission_keep.py); OMIT, ABSENT, no row, another gate or tag, or a record that is
    missing or does not match fail. Rule 4 is unchanged."""
    vk = _view_kind(path, ctx)
    if vk is None:
        return False, None, f'not a view directory: {path}'
    U, S_, kind, tier, tiers = vk
    if tier != 'sublst':
        return True, None, 'n/a: tier rules 3 and 4 are tested on the sub-LST views (deep: catalog)'
    from exopipe.phase3.core import env
    env.legacy()
    from phase3_tier_rules import deep_search_refused, deep_search_published, flux_scale_failed     # clv15, in place
    from exopipe.phase3.lib.catalog.wraps import omission_keep as OK
    from exopipe.phase3.lib.serve import tenmin_removals as TR
    old = set(_S().SUBLST_SERVED_TEST_OLD_LSTS)
    mem = defaultdict(list)
    for p in glob.glob(os.path.join(path, '*_source_members.csv')):
        for m in _rows(p):
            mem[(m['source_id'], m['band'])].append(m)
    bad, nold, nd, nkeep, om = [], 0, 0, 0, None
    for p, rr in _view_rows(path):
        for r in rr:
            dets = sorted({(m['cand_id'], m['det_date']) for m in mem.get((r['source_id'], r['band']), [])}
                          | {(r.get('best_cand_id', ''), r.get('best_date', ''))})
            for cid, date in dets:
                c = cid.split('_')
                if len(c) < 3 or not date:
                    continue
                lst, night = c[1], date[:10]
                nd += 1
                why = deep_search_refused(lst, night, r['band'], S_)
                if why:                                    # rule 3: kept only by the deep omission's KEEP of the cell
                    om = om or TR.BuildOmission(U, ctx.get('omission_sha256'))
                    keep, note = om.keeps((lst, r['band'], night, S_), why,
                                          OK.pin_attempt(deep_search_published(), lst, r['band'], S_))
                    if keep:
                        why, nkeep = '', nkeep + 1
                    else:
                        why = f'{why}; {note}'
                why = why or flux_scale_failed(lst, night, r['band'])
                if why:
                    if lst in old:
                        nold += 1
                    else:
                        bad.append((r['source_id'], r['band'], cid, why))
    kept = f'; {nkeep} in deep-refused cells the deep omission keeps, record {om.ref()}' if nkeep else ''
    return not bad, len(bad), (f'{nd} detections pass tier rules 3 and 4 ({nold} in not-yet-re-run LSTs {sorted(old)}{kept})'
                               if not bad else f'{len(bad)} detections fail tier rule 3 or 4, e.g. {bad[:2]}{kept}')


# =====================================================================================================================
# judgement_journal
# =====================================================================================================================
@content_test('judgement_journal')
def parses_append_only(path, carried_from=None, labels_of=None, **ctx):
    """Every line is a JSON object; a copied journal (sub-LST carry) starts with every line of its source; one of an earlier version that
    is served again (``labels_of``: the journal of the version it follows) holds every line that a reviewer's act wrote there."""
    n = 0
    with open(path) as f:
        lines = f.read().splitlines()
    for i, l in enumerate(lines, 1):
        if not l.strip():
            continue
        try:
            o = json.loads(l)
        except ValueError as e:
            return False, i, f'line {i} is not JSON ({e})'
        if not isinstance(o, dict):
            return False, i, f'line {i} is not a JSON object'
        n += 1
    if carried_from:
        src = open(carried_from).read().splitlines()
        if lines[:len(src)] != src:
            return False, n, f'does not start with the {len(src)} lines of {carried_from}'
    if labels_of:
        from exopipe.phase3.lib.serve import journals
        lacks = journals._lacks('', journals._lines(labels_of), lines)
        if lacks:
            return False, n, f'lacks {len(lacks)} lines written on the pages of {labels_of}, e.g. {lacks[0][:200]}'
    return True, n, f'{n} records' + (f', starts with its source {carried_from}' if carried_from else '') + (
        f', holds every line written on the pages of {labels_of}' if labels_of else '')


@content_test('judgement_journal')
def carry_consistent(path, **ctx):
    """With carry_report.csv beside the journal: every carried record has carried_from_run / carried_from_source /
    shared_detections; their count equals the report's 'carried' rows; no CONFLICT row's source was carried
    (snapshot_carry_judgements.py:101-126; deep_carry_judgements.py:105-127). The note is not tested: since Gregg 2026-12-02
    ("please get rid of these") a carried note is his own note only, and older 'CARRIED from' notes are allowed. A
    note-correction record (note_correction set: the 2026-12-02 cleanup appended the carried record unchanged except
    judge_note) is not a carry and is not counted; it must name a source that has a carried record."""
    rp = os.path.join(os.path.dirname(path), 'carry_report.csv')
    if not os.path.exists(rp):
        return True, None, 'n/a: no carry report (no carry into this journal)'
    rep = _rows(rp)
    recs = [json.loads(l) for l in open(path) if l.strip()]
    carried = [r for r in recs if 'carried_from_run' in r and not r.get('note_correction')]
    bad = [r.get('source_id') for r in carried if not (r.get('carried_from_source') and r.get('shared_detections'))]
    have = {r.get('source_id') for r in carried}
    bad += [r.get('source_id') for r in recs if r.get('note_correction') and r.get('source_id') not in have]
    n_rep = sum(1 for r in rep if r.get('outcome') == 'carried')
    # the LAST report row of a new source decides, against the journal's FINAL state (latest record; a retract clears): an
    # appended carry (design B, the lines journalled between the carry and the swap) re-derives an identity, so a later row
    # supersedes an earlier one; a source whose last row is a CONFLICT must not end holding a carried judgement. For a one-pass
    # carry (production's tools) each source has one row and this is the old test.
    last, final = {}, {}
    for r in rep:
        if r.get('new_source'):
            last[r['new_source']] = str(r.get('outcome', ''))
    for r in recs:
        if r.get('action') == 'retract':
            final.pop(r.get('source_id'), None)
        elif r.get('scope', 'source') == 'source' and r.get('action') == 'classify':
            final[r.get('source_id')] = r
    conf_carried = [s for s, o in sorted(last.items()) if o.startswith('CONFLICT') and 'carried_from_run' in final.get(s, {})]
    ok = not bad and n_rep == len(carried) and not conf_carried
    return ok, len(carried), (f'{len(carried)} carried records = {n_rep} report rows' if ok else
                              f'carried {len(carried)} vs report {n_rep}; malformed {bad[:3]}; conflicts carried '
                              f'{conf_carried[:3]}')


@content_test('judgement_journal')
def copies_repeat_their_line(path, **ctx):
    """Every carried line of an in-place deep pass or of its way back (journals._corrections) names an earlier line of this journal that a
    reviewer's act wrote, under the id that line has: a copy repeats that label, its verdict and time, and is parked only under that id
    and line; a retraction ``carried_as`` 'retracted' repeats a retraction."""
    from exopipe.phase3.lib.catalog import grouping_stage as GS
    from exopipe.phase3.lib.serve import journals
    lines = [l for l in open(path)]
    recs = [json.loads(l) if l.strip() else {} for l in lines]
    carried = [(i, r) for i, r in enumerate(recs) if GS.COPIED_LINE in r and not r.get('note_correction_ts')]

    def same(i, r):
        k = r[GS.COPIED_LINE] - 1
        of = recs[k] if 0 <= k < i and journals._own_line('', lines[k]) else {}
        if not of or of.get('source_id') != r.get('carried_from_source'):
            return False
        if r.get('action') == 'retract':
            return r.get('carried_as') == journals.MOVED or r.get('carried_as') == journals.TAKEN_BACK and of.get('action') == 'retract'
        return (of.get('action'), GS._vnorm(of), of.get('ts')) == ('classify', GS._vnorm(r), r.get('ts')) and (
            not GS.is_parked(r['source_id']) or r['source_id'] == GS.PARKED.format(of['source_id'], k + 1))
    bad = [f'line {i + 1} ({r.get("source_id")})' for i, r in carried if not same(i, r)]
    return not bad, len(carried), (f'{len(carried)} carried lines, each of the line it names' if not bad else
                                   f'{len(bad)} carried lines do not say what the line they name says: {", ".join(bad[:5])}')


@content_test('judgement_journal')
def hold_rule(path, **ctx):
    """With carry_missed.csv beside the journal (snapshot): it lists only verdicts in HOLD_FP_VERDICTS (G19)."""
    mp = os.path.join(os.path.dirname(path), 'carry_missed.csv')
    if not os.path.exists(mp):
        return True, None, 'n/a: no carry_missed.csv'
    fpv = set(_S().HOLD_FP_VERDICTS)
    rows = _rows(mp)
    notfp = [r['old_source'] for r in rows if r.get('judge_confidence', '') not in fpv]
    return not notfp, len(notfp), (f'{len(rows)} missed verdicts, all FP' if not notfp else
                                   f'{len(notfp)} missed verdicts are not FP: {notfp[:5]}')


# =====================================================================================================================
# hub_page
# =====================================================================================================================
@content_test('hub_page')
def registry_matches(path, expected=None, **ctx):
    """Review hub: registry.json well formed (V and I rows; every entry an int port, or no port and an 'href' - a static
    site, build_review_hub.py:47); each served page's entry (ctx expected=[(S, tier, {k: v})]) holds its run, port,
    generation, served, live=1; index.html (when tested) IS the page build_review_hub.py renders from registry.json at
    its own 'Page generated' time, byte for byte (lib/serve/hub.render, the port of exopipe_ops 4c42f91: per Stokes row
    and tier the tier's page - the live combined view first - and its forced button, the three links and the interim
    known-LPT link, no tunnel line; Gregg 2026-10-27 and 2026-11-24)."""
    d = os.path.dirname(os.path.abspath(path))
    reg_p = os.path.join(d, 'registry.json')
    if not os.path.exists(reg_p):
        return True, None, 'n/a: not the review hub (no registry.json beside it)'
    try:
        reg = json.load(open(reg_p))
    except ValueError as e:
        return False, None, f'registry.json unreadable ({e})'
    bad = []
    for S_ in 'VI':
        if not isinstance(reg.get(S_), dict):
            bad.append(f'no Stokes {S_} row')
            continue
        for t, e in reg[S_].items():
            if not isinstance(e, dict):
                bad.append(f'{S_} {t}: not an entry ({e!r})')
            elif 'port' in e or not e.get('href'):
                if not isinstance(e.get('port'), int):
                    bad.append(f'{S_} {t}: port {e.get("port")!r} is not an int' + ('' if 'port' in e else ' (and no href)'))
    for S_, t, want in expected or ():
        e = (reg.get(S_) or {}).get(t)
        if e is None:
            bad.append(f'{S_} {t}: no entry')
            continue
        for k, v in want.items():
            v2 = (v == '1') if k == 'live' and isinstance(v, str) else (int(v) if k == 'port' else v)
            if e.get(k) != v2:
                bad.append(f'{S_} {t}: {k}={e.get(k)!r}, expected {v2!r}')
    if os.path.basename(path) == 'index.html':
        from exopipe.phase3.core.record import Refusal
        from exopipe.phase3.lib.serve import hub
        page = open(path).read()
        when = hub.page_generated(page)
        if when is None:
            bad.append('index.html was not generated from registry.json (no "Page generated ... from registry.json" note)')
        else:
            try:
                want = hub.render(reg, when)
            except (Refusal, KeyError, TypeError, AttributeError) as e:
                want = None
                bad.append(f'the registry cannot be rendered ({e})')
            if want is not None and page != want:
                bad.append('index.html is not the page build_review_hub.py renders from registry.json '
                           f'(generated {when}): {hub.first_difference(page, want)}')
    return not bad, len(bad), '; '.join(bad[:4]) if bad else 'registry and page consistent'


@content_test('hub_page')
def greenlit_only(path, **ctx):
    """Inspection hub: exactly the rows of inspection_greenlit.csv whose status is 'greenlit' appear, each with its port
    (build_inspection_hub.py:19, 31-43)."""
    if os.path.basename(path) != 'index.html' or os.path.exists(os.path.join(os.path.dirname(path), 'registry.json')):
        return True, None, 'n/a: not the inspection hub'
    import html as _html
    page = open(path).read()
    rows = _rows(_S().INSPECTION_GREENLIT)
    bad = []
    green = [r for r in rows if (r.get('status') or '').strip() == 'greenlit']
    for r in green:
        if f'href="http://localhost:{_html.escape(r["port"])}/"' not in page or _html.escape(r['label']) not in page:
            bad.append(f'greenlit {r["port"]} missing')
    for r in rows:
        if r not in green and f'href="http://localhost:{_html.escape(r["port"])}/"' in page:
            bad.append(f'non-greenlit {r["port"]} linked')
    return not bad, len(green), '; '.join(bad[:3]) if bad else f'{len(green)} greenlit pages, nothing else'


# =====================================================================================================================
# served_page / stopped_page
# =====================================================================================================================
def _rec(path):
    with open(path) as f:
        return json.load(f)


def _where(rec):
    """(port, path) of a served page's index: a registered page at /p/<id>/ on the two-port server's review listener, a page
    with a server of its own at / on its port."""
    if rec.get('registered'):
        return rec['listener'], f'/p/{rec["id"]}/'
    return rec['port'], '/'


@content_test('served_page')
def live(path, **ctx):
    """GET of the page's index answers 200 within INDEX_READ_TIMEOUT_S (registered: http://127.0.0.1:<review listener>/p/<id>/;
    a server of its own: http://127.0.0.1:<port>/)."""
    from exopipe.phase3.lib.serve import procs
    rec = _rec(path)
    port, p = _where(rec)
    st, body = procs.http_get(port, p, timeout=_S().INDEX_READ_TIMEOUT_S)
    return st == 200, st, f'{port}{p} answers {st}' + ('' if st == 200 else f' ({body[:80]})')


def _registered_now(rec):
    """[failures] of a registered page now: its registry entry is the recorded one (two_port.entry_md5: what the page is
    built from), the server on the listener reads that registry, and the page it built (when built) is of that entry."""
    from exopipe.phase3.lib.serve import register, two_port
    bad = []
    try:
        with open(rec['registry']) as f:
            cur = next((e for e in json.load(f).get('pages', []) if e.get('id') == rec['id']), None)
    except (OSError, ValueError) as e:
        return [f'registry {rec["registry"]} unreadable ({e})']
    want = two_port.entry_md5(rec['entry'])
    if cur is None:
        bad.append(f'{rec["id"]} is not in {rec["registry"]}')
    elif two_port.entry_md5(cur) != want:
        bad.append(f'the registry entry {rec["id"]} is not the recorded one (registered again since)')
    st = register.server_status(rec['listener'])
    if st is None:
        bad.append(f'the two-port server on {rec["listener"]} does not answer /_status')
    elif os.path.realpath(st.get('registry') or '') != os.path.realpath(rec['registry']):
        bad.append(f'the two-port server on {rec["listener"]} reads {st.get("registry")}, not {rec["registry"]}')
    else:
        for b in st.get('backends') or []:
            x = (b.get('built') or {}).get(rec['id'])
            if x and x.get('entry') != want:
                bad.append(f'the server\'s build of {rec["id"]} is of another entry ({x.get("entry")})')
    return bad


@content_test('served_page')
def same_process(path, **ctx):
    """Registered: the registry holds the recorded entry, the two-port server on the listener reads that registry and its build
    of the page is of that entry. A server of its own: the pid listening on the port is the recorded pid, its argv is the
    recorded argv (so its --run is this run), its environment carries the recorded SERVER_ENV values."""
    from exopipe.phase3.lib.serve import procs
    rec = _rec(path)
    if rec.get('registered'):
        bad = _registered_now(rec)
        return not bad, rec['id'], '; '.join(bad[:4]) if bad else f'{rec["id"]} registered as recorded, serves {rec.get("run")}'
    pids = procs.listeners(rec['port'])
    if pids != [rec['pid']]:
        return False, pids, f'port {rec["port"]} listened by {pids}, recorded pid {rec["pid"]}'
    info = procs.proc_info(rec['pid'])
    bad = []
    if info is None or info['argv'] != rec['argv']:
        bad.append('argv differs from the record')
    if rec.get('program', 'classify') == 'classify' and procs.argv_value(rec['argv'], '--run') != rec.get('run'):
        bad.append(f'--run is not {rec.get("run")}')
    try:
        env = procs.environ(rec['pid'])
    except OSError as e:
        env = {}
        bad.append(f'environ unreadable ({e})')
    for k, v in (rec.get('env') or {}).items():
        if env.get(k) != v:
            bad.append(f'{k}={env.get(k)!r}, recorded {v!r}')
    if rec.get('inspect') and '--inspect' not in rec['argv']:
        bad.append('twin without --inspect')
    return not bad, rec['pid'], '; '.join(bad[:4]) if bad else f'pid {rec["pid"]} serves {rec.get("run")}'


@content_test('served_page')
def sources_listed(path, **ctx):
    """Distinct URL-decoded /source/<id> links on the index = expected_sources (snapshot: queue length,
    snapshot_rechain_batch.sh:419-426; deep / sub-LST: the first-presentation identities of the server's own App). An index that is
    sent in parts (procs.index_pages) is read to its last part. The count takes only sources the index lists: one the server
    hides on the index (no page does today) would fail here."""
    from exopipe.phase3.lib.serve import procs
    rec = _rec(path)
    if rec.get('program', 'classify') != 'classify':
        return True, None, f'n/a: a {rec.get("program")} page has no source index'
    if rec.get('expected_sources') is None and str(rec.get('expected_kind') or '').startswith('restart'):
        return True, None, 'n/a: a restart with the same argv over unchanged files (restart_server_same_argv.sh)'
    if rec.get('expected_sources') is None:
        return False, None, 'no expected_sources recorded'
    port, p = _where(rec)
    st, body = procs.http_get(port, p, timeout=_S().INDEX_READ_TIMEOUT_S)
    if st != 200:
        return False, st, f'index answers {st}'
    ids, parts = procs.index_source_ids(body), procs.index_pages(body)
    for k in range(2, parts + 1):
        st, body = procs.http_get(port, f'{p}?page={k}', timeout=_S().INDEX_READ_TIMEOUT_S)
        if st != 200:
            return False, st, f'part {k} of {parts} of the index answers {st}'
        ids |= procs.index_source_ids(body)
    n = len(ids)
    ok = n == rec['expected_sources']
    return ok, n, (f'{n} sources listed' + (f' in {parts} parts of the index' if parts > 1 else '')
                   + f', expected {rec["expected_sources"]} ({rec.get("expected_kind")})')


# =====================================================================================================================
# page_registration
# =====================================================================================================================
@content_test('page_registration')
def entries_registered(path, **ctx):
    """Every entry of the registration stands in registry.json as merged (its build identity, two_port.entry_md5) and in
    registered_pages.json as given; registry.json passes the server's own loader (two_port.load_registry)."""
    from exopipe.phase3.lib.serve import two_port
    rec = _rec(path)
    bad = []
    try:
        two_port.load_registry(rec['registry'])
    except Exception as e:                       # noqa: BLE001 - reported
        bad.append(f'registry.json refused by the server\'s loader: {e}')
    try:
        reg = {e['id']: e for e in json.load(open(rec['registry'])).get('pages', [])}
        regd = {e['id']: e for e in json.load(open(rec['registered'])).get('pages', [])}
    except (OSError, ValueError, KeyError) as e:
        return False, None, f'unreadable: {e}'
    for e in rec['entries']:
        if e['id'] not in reg or two_port.entry_md5(reg[e['id']]) != two_port.entry_md5(e):
            bad.append(f'{e["id"]}: not in registry.json as merged')
    for e in rec['given']:
        if regd.get(e['id']) != e:
            bad.append(f'{e["id"]}: not in registered_pages.json as given')
    return not bad, len(rec['entries']), '; '.join(bad[:4]) if bad else f'{len(rec["entries"])} entries registered as recorded'


@content_test('page_registration')
def one_change(path, **ctx):
    """The registration changed registry.json in a way the server sees: a new inode (an atomic replace) and a modification
    time strictly later, in whole seconds, than before (register_page.py:48-53; Lustre keeps whole seconds)."""
    rec = _rec(path)
    a, b = rec.get('previous_state'), rec.get('state')
    if not b:
        return False, None, 'no state recorded'
    if not a:
        return True, None, 'the registry was created by this registration'
    ok = a[0] != b[0] and int(b[2] // 10 ** 9) > int(a[2] // 10 ** 9)
    return ok, None, (f'registry state {a} -> {b}' + ('' if ok else ': NOT a change the server sees by inode and whole-second '
                                                                    'modification time'))


# =====================================================================================================================
# tenmin_page_context (page_context_tenmin.py, sublst_cumulative.sh:295-300)
# =====================================================================================================================
PCTX_TOOL = 'page_context_tenmin.py'    # the sidecars' 'builder' (page_context_tenmin.py TOOL)
PCTX_VIEWS = ('source_catalogs_V', 'source_catalogs_I', 'source_catalogs_V_multi', 'source_catalogs_I_multi')   # its VIEWS
PCTX_PNG_RE = re.compile(r'^rank\d+_(\d{2}h)_(\d{4}-\d{2}-\d{2})(?:_bin(\d+))?_([A-Za-z0-9]+?)(_blind)?\.png$')  # its PNG_RE
PCTX_HEADS = ('10-minute windows searched el>', 'global noise V:', 'global noise I:',
              'chain survivors in this window frame, Stokes V (n_v_epoch):',
              'chain survivors in this window frame, Stokes I (n_i_epoch):', 'beam epoch/master:')   # its six ctx_lines


def _pctx_dir(path, rdir):
    """(panels, bad, other, nobin) of one review dir (sidecar_per_panel)."""
    bad, n, other, nobin = [], 0, 0, 0
    for fn in sorted(os.listdir(rdir)):
        m = PCTX_PNG_RE.match(fn)
        if not m:
            continue
        if m.group(3) is None:
            nobin += 1
            continue
        n += 1
        sc = os.path.join(rdir, fn[:-4] + '.page.json')
        try:
            obj = json.load(open(sc))
        except (OSError, ValueError) as e:
            bad.append(f'{os.path.relpath(sc, path)}: {type(e).__name__}')
            continue
        if obj.get('builder') != PCTX_TOOL:
            other += 1
            continue
        lines = obj.get('ctx_lines') or []
        frame = [m.group(1), m.group(4), '%sT%02d' % (m.group(2), int(m.group(3)))]
        if len(lines) != len(PCTX_HEADS) or not all(str(l_).startswith(h) for l_, h in zip(lines, PCTX_HEADS)):
            bad.append(f'{os.path.relpath(sc, path)}: ctx_lines {lines[:2]}...')
        elif obj.get('frame') != frame:
            bad.append(f'{os.path.relpath(sc, path)}: frame {obj.get("frame")} != {frame}')
    return n, bad, other, nobin


@content_test('tenmin_page_context')
def sidecar_per_panel(path, **ctx):
    """Every panel of the run's four review views (each survivor's review_dir, a rank*.png with a window bin) has its
    <png>.page.json: ctx_lines = the six run-context lines in order (windows searched, global noise V / I, chain survivors V / I,
    beam epoch/master) and frame = [LST, band, <night>T<bin>] of the panel's own name. A sidecar another builder wrote (deep
    pages) is left as it is, as the tool leaves it; a panel without a window bin has no 10-minute frame (counted). Review
    dirs are read 8 at a time."""
    from concurrent.futures import ThreadPoolExecutor
    dirs = set()
    for view in PCTX_VIEWS:
        for sf in sorted(glob.glob(os.path.join(path, view, '*_sources_survivors.csv'))):
            for row in _rows(sf):
                if row.get('review_dir') and os.path.isdir(os.path.join(path, row['review_dir'])):
                    dirs.add(os.path.join(path, row['review_dir']))
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda d: _pctx_dir(path, d), sorted(dirs)))
    n, other, nobin = (sum(r[i] for r in res) for i in (0, 2, 3))
    bad = [b for r in res for b in r[1]]
    if not n:
        return False, 0, f'no 10-minute panel in the review dirs of {", ".join(PCTX_VIEWS)}'
    return not bad, len(bad), ('; '.join(bad[:4]) if bad else
                               f'{n} panels with their run-context sidecar ({other} written by another builder, kept; '
                               f'{nobin} panels without a window bin)')


@content_test('tenmin_page_context')
def no_orphan_sidecars(path, **ctx):
    """No sidecar written by page_context_tenmin.py stands without its panel (the tool removes them)."""
    orph, n = [], 0
    for sc in glob.glob(os.path.join(path, 'candidates', '*', '*', '*.page.json')):
        if os.path.exists(sc[:-10] + '.png'):
            continue
        try:
            if json.load(open(sc)).get('builder') == PCTX_TOOL:
                orph.append(os.path.relpath(sc, path))
        except (OSError, ValueError):
            pass
        n += 1
    return not orph, len(orph), ('; '.join(orph[:4]) if orph else f'no orphan sidecar ({n} sidecars without a panel, '
                                                                    f'none of them written by {PCTX_TOOL})')


# =====================================================================================================================
# bright_source_filter (bright_source_filter_precompute.py) and scintillation_index (scintillation_index.py); Gregg 2026-11-12,
# R-GREGG-20261112-FILTERS-FINALIZE-BRIGHT-AND-SCINTILLATION
# =====================================================================================================================
BSF_GROUPS = (('det_cand', 'det_ra', 'det_dec', 'det_stokes', 'det_cell', 'det_sin_el', 'dfront_n', 'det_peak', 'det_psr'),
              ('ctl_cell', 'ctl_sin_el', 'cfront_n'),
              ('cell_lst', 'cell_bandname', 'cell_band', 'cell_beam_deg', 'cell_freq', 'cell_ep_I', 'cell_ep_V', 'cell_cap_sr',
               'cell_n_draw', 'cell_n_src'),
              ('pair_det', 'pair_snr', 'pair_sep'), ('dfront_snr', 'dfront_sep', 'dfront_flux'), ('cfront_snr', 'cfront_sep'))
SCI_FIELDS = ('lst', 'date', 'band', 'scint_index', 'n_sources', 'n_frames', 'pct_in_band', 'state')   # scintillation_index FIELDS


def _bsf(path):
    """bright_source_filter_precompute.load: the arrays without a memory map or pickles, meta parsed."""
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        Z = {k: z[k] for k in z.files}
    Z['meta'] = json.loads(str(Z['meta']))
    return Z


@content_test('bright_source_filter')
def arrays_consistent(path, tier=None, stokes=None, cadence=None, **ctx):
    """The npz loads without pickles and its meta parses, naming the tier asked for (and the Stokes and cadence asked for: the
    snapshot tier's one file per Stokes and cadence); each array group (per detection, per control,
    per cell, heatmap pairs, detection fronts, control fronts) has one length; the front counts sum to the front arrays' lengths
    (the tool's own assert); every pair, detection cell (-1 = none) and control cell indexes inside its table."""
    Z = _bsf(path)
    bad = []
    for k, want in (('tier', tier), ('stokes', stokes), ('cadence', cadence)):
        if want and Z['meta'].get(k) != want:
            bad.append(f"meta {k} {Z['meta'].get(k)!r}, not {want!r}")
    for g in BSF_GROUPS:
        miss = [k for k in g if k not in Z]
        n = {k: len(Z[k]) for k in g if k in Z}
        if miss or len(set(n.values())) > 1:
            bad.append(f'arrays {g[0]}..: missing {miss}' if miss else f'lengths differ {n}')
    if bad:
        return False, len(bad), '; '.join(bad)
    nd, nc = len(Z['det_cand']), len(Z['cell_lst'])
    if int(Z['dfront_n'].sum()) != len(Z['dfront_snr']) or int(Z['cfront_n'].sum()) != len(Z['cfront_snr']):
        bad.append('front counts do not sum to the front arrays')
    for k, lo, hi in (('pair_det', 0, nd), ('det_cell', -1, nc), ('ctl_cell', 0, nc)):
        if len(Z[k]) and (int(Z[k].min()) < lo or int(Z[k].max()) >= hi):
            bad.append(f'{k} outside [{lo}, {hi})')
    return not bad, len(bad), ('; '.join(bad) if bad else
                               f"tier {Z['meta'].get('tier')}: {nd} detections, {nc} cells, {len(Z['ctl_cell'])} controls, "
                               f"{len(Z['pair_det'])} heatmap pairs")


@content_test('bright_source_filter')
def parents_current(path, **ctx):
    """Every parent catalog the file was built from (meta 'catalogs', by real path) exists with the modification time it recorded
    ('catalog_mtimes'): the precompute is current against its Master sources."""
    m = _bsf(path)['meta']
    cats, mt = m.get('catalogs') or {}, m.get('catalog_mtimes') or {}
    if not cats:
        return False, 0, 'no parent catalog recorded'
    bad = [f'{k}: {"missing" if not os.path.isfile(p) else "changed since"}' for k, p in sorted(cats.items())
           if not os.path.isfile(p) or abs(os.path.getmtime(p) - float(mt.get(k, -1))) > 1e-3]
    return not bad, len(bad), '; '.join(bad[:4]) if bad else f'{len(cats)} parent catalogs, each unchanged since the precompute'


def _sci_meta(path):
    return json.load(open(os.path.join(os.path.dirname(path), 'scintillation_index.json')))


@content_test('scintillation_index')
def table_matches_definition(path, tier=None, **ctx):
    """scintillation_index.csv has the tool's columns and the scintillation_index.json beside it parses: its tier is the one asked
    for; default_hidden is false on every tier (Gregg 2026-11-14 "I want the slider to start ar 100%, so nothing is hidden at the
    start", R-GREGG-20261114-SCINTILLATION-SLIDER-STARTS-AT-100, exopipe_ops 73ae49b; before, true on the snapshot tier); hour_bands = the
    table's rows and its per-band counts = the table's states; each row's state follows its percentile (above worst_pct: the
    first state; measured otherwise: the second; no index: the third, with no percentile)."""
    try:
        meta = _sci_meta(path)
    except (OSError, ValueError) as e:
        return False, None, f'scintillation_index.json: {e}'
    with open(path, newline='') as f:
        rd = csv.DictReader(f)
        head, rows = tuple(rd.fieldnames or ()), list(rd)
    bad = []
    if head != SCI_FIELDS:
        bad.append(f'columns {head}')
    if tier and meta.get('tier') != tier:
        bad.append(f"tier {meta.get('tier')!r}, not {tier!r}")
    if meta.get('default_hidden') is not False:
        bad.append(f"default_hidden {meta.get('default_hidden')} on tier {meta.get('tier')}")
    if meta.get('hour_bands') != len(rows):
        bad.append(f"hour_bands {meta.get('hour_bands')} != {len(rows)} rows")
    states, worst = meta.get('states') or [], float(meta.get('worst_pct', 'nan'))
    counts, wrong = defaultdict(Counter), []
    for r in rows if not bad else ():
        counts[r['band']][r['state']] += 1
        if r['scint_index'] == '':
            want = states[2] if r['pct_in_band'] == '' else None
        else:
            want = states[0] if float(r['pct_in_band']) > worst else states[1]
        if r['state'] != want:
            wrong.append(f"{r['lst']} {r['date']} {r['band']}: {r['state']!r} at {r['pct_in_band'] or 'no'} pctile")
    if wrong:
        bad.append(f'{len(wrong)} rows whose state does not follow the percentile, e.g. {wrong[0]}')
    if not bad:
        mc = {b: {s_: n for s_, n in c.items() if n} for b, c in (meta.get('counts') or {}).items()}
        if mc != {b: dict(c) for b, c in counts.items()}:
            bad.append('the json counts per band are not the table\'s states')
    return not bad, len(bad), ('; '.join(bad) if bad else
                               f"tier {meta.get('tier')}: {len(rows)} hour-bands in {len(counts)} bands, default_hidden "
                               f"{meta.get('default_hidden')}")


@content_test('scintillation_index')
def run_own_hours(path, **ctx):
    """Only the run's own hours are ranked: every (LST, night) of the table is a cell of the run's master_catalog.csv (a 10-minute
    date's T<k> suffix dropped), as the tool reads them. A forced-photometry run's hours come from its forced record (n/a here)."""
    try:
        meta = _sci_meta(path)
    except (OSError, ValueError) as e:
        return False, None, f'scintillation_index.json: {e}'
    if meta.get('forced_run'):
        return True, None, 'n/a: a forced-photometry run (its hours come from the forced record)'
    mc = os.path.join(os.path.dirname(path), 'master_catalog.csv')
    if not os.path.isfile(mc):
        return False, None, f'no {mc}'
    cells = set()
    with open(mc, newline='') as f:
        for r in csv.DictReader(f):
            if r.get('lst') and r.get('date'):
                cells.add((r['lst'], r['date'][:10]))
    rows = _rows(path)
    out = sorted({(r['lst'], r['date']) for r in rows} - cells)
    return not out, len(out), (f'{len(out)} (LST, night) not in master_catalog.csv, e.g. {out[:3]}' if out else
                               f'{len({(r["lst"], r["date"]) for r in rows})} hours, all cells of master_catalog.csv '
                               f'({len(cells)} cells)')


# =====================================================================================================================
# snapshot_page_context (page_context_snapshot.py, snapshot_serve.sh:171-181) and detections_index (build_detections_index.py,
# snapshot_serve.sh:191-198) on a snapshot review copy
# =====================================================================================================================
SPCTX_TOOL = 'page_context_snapshot.py'     # the sidecars' and frame_counts.json's 'builder' (page_context_snapshot.py TOOL)
SPCTX_PNG_RE = re.compile(r'^rank\d+_(\d{2}h)_(\d{4}-\d{2}-\d{2})_([A-Za-z]+|\d+MHz)(\d{14})(1min)?\.png$')   # its PNG
SPCTX_HEADS = (('hours searched el>', 'transient-search view of the counts'), ('global noise V:',), ('global noise I:',),
               ('served detections in this frame, Stokes I (n_i_epoch):',),
               ('served detections in this frame, Stokes V (n_v_epoch):',),
               ('scintillation of the hour and band:',), ('beam epoch/hour:',))   # its ctx_lines, in order (own view or forced run)
SPCTX_NO_SCINT = 'scintillation of the hour and band: not computed for this run'
SPCTX_VIEW_LINE = 'transient-search view of the counts and populations below: '   # a forced run's first line + view name
SNAP_CAND_RE = re.compile(r'^(\d\dh_\d{4}-\d\d-\d\d)_(\w+?)_([IV])_(10s|1min)_(\d{8}_\d{6})')   # a snapshot cand_id


@content_test('snapshot_page_context')
def frame_counts_match_members(path, **ctx):
    """The n_i_epoch / n_v_epoch sliders' input (R-GREGG-20261114-NEPOCH-SLIDERS-PER-FRAME): <run>/frame_counts.json written by
    page_context_snapshot.py names the run as its own view; it holds exactly the Stokes and tiers of the run's
    source_catalogs_<S>_<tier>/*_source_members.csv, each with its per-band histogram; and every frame_counts_<S>_<tier>.csv.gz
    equals an independent count of those member rows per frame (cell, band, ts; cand_id parsed here) over the json's hour-cells."""
    fj = os.path.join(path, 'frame_counts.json')
    try:
        meta = json.load(open(fj))
    except (OSError, ValueError) as e:
        return False, None, f'frame_counts.json: {type(e).__name__}: {e}'
    bad = []
    if meta.get('builder') != SPCTX_TOOL:
        bad.append(f"builder {meta.get('builder')!r}")
    if os.path.realpath(meta.get('view') or '') != os.path.realpath(path):
        return False, None, f"frame_counts.json names the view {meta.get('view')!r}, not this run (a forced run's pointer)"
    held = set()
    count = defaultdict(Counter)
    for mf in glob.glob(os.path.join(path, 'source_catalogs_[IV]_*', '*_source_members.csv')):
        st = os.path.basename(os.path.dirname(mf))[len('source_catalogs_'):]
        if st.count('_') != 1 or st.split('_')[1] not in ('10s', '1min'):
            continue
        held.add(st)
        with open(mf, newline='') as f:
            for r in csv.DictReader(f):
                m = SNAP_CAND_RE.match(r.get('cand_id') or '')
                if m:
                    cell, band, S, T, ts = m.groups()
                    count[f'{S}_{T}'][(cell, band, ts)] += 1
    if set(meta.get('held') or ()) != held:
        bad.append(f"held {sorted(meta.get('held') or ())} != the run's member catalogs {sorted(held)}")
    cells = set(meta.get('cells') or ())
    if not cells:
        bad.append('no hour-cells')
    nrows = 0
    for st in sorted(held):
        if not (meta.get('hist') or {}).get(st):
            bad.append(f'{st}: no histogram')
        want = {k: n for k, n in count[st].items() if k[0] in cells}
        tab = os.path.join(path, f'frame_counts_{st}.csv.gz')
        try:
            with gzip.open(tab, 'rt', newline='') as f:
                got = {(r['cell'], r['band'], r['ts']): int(r['n']) for r in csv.DictReader(f)}
        except (OSError, ValueError, KeyError) as e:
            bad.append(f'{os.path.basename(tab)}: {type(e).__name__}')
            continue
        nrows += len(got)
        diff = sorted(k for k in set(want) | set(got) if want.get(k) != got.get(k))
        if diff:
            bad.append(f'{st}: {len(diff)} frames differ from the member rows, e.g. {diff[0]} table {got.get(diff[0])} members '
                       f'{want.get(diff[0])}')
    return not bad, len(bad), ('; '.join(bad[:4]) if bad else
                               f'{len(held)} Stokes/tiers {sorted(held)}, {nrows} frames with a served detection, each equal to the '
                               f'member rows counted here, over {len(cells)} hour-cells')


@content_test('snapshot_page_context')
def frames_admitted(path, **ctx):
    """Every frame holding a served detection is a frame the search admitted: for each row with n > 0 of the run's
    frame_counts_<S>_<tier>.csv.gz (the member rows per frame, frame_counts_match_members), the search's own noise table
    <paths.SNAPSHOT_FLEET_OUT>/<cell>/noise_<band>_<S>_median[_1min].csv holds the frame's row (ts; block_ts in a table without
    ts, as page_context_snapshot.py reads it) with admitted 1. The search drops every candidate of a frame it refuses
    (phase3_snapshot_search.detect: hard cap, noise outlier, flood; the 1-minute tier the same) and the chain takes its
    candidates as written, so a member row in a refused frame, in a frame the table does not hold, or under a missing table
    means the view was built from another search than the one whose noise tables are on disk (2026-11-14: 1,452 member rows of
    Run_SNAPCOMB_20261107 in 613 frames, 1,445 of them in its 2025-04-05 cells after their 2026-11-13 frame-time rerun)."""
    from concurrent.futures import ThreadPoolExecutor
    from exopipe.phase3.config import CFG
    try:
        meta = json.load(open(os.path.join(path, 'frame_counts.json')))
    except (OSError, ValueError) as e:
        return False, None, f'frame_counts.json: {type(e).__name__}: {e}'
    if os.path.realpath(meta.get('view') or '') != os.path.realpath(path):
        return False, None, f"frame_counts.json names the view {meta.get('view')!r}, not this run (a forced run's pointer)"
    frames = defaultdict(list)
    for st in sorted(meta.get('held') or ()):
        S, T = st.split('_', 1)
        try:
            with gzip.open(os.path.join(path, f'frame_counts_{st}.csv.gz'), 'rt', newline='') as f:
                for r in csv.DictReader(f):
                    if int(r['n']) > 0:
                        frames[(r['cell'], r['band'], S, T)].append((r['ts'], int(r['n'])))
        except (OSError, ValueError, KeyError) as e:
            return False, None, f'frame_counts_{st}.csv.gz: {type(e).__name__}: {e}'
    if not frames:
        return False, 0, f'no frame with a served detection in the frame counts of {sorted(meta.get("held") or ())}'
    root = CFG.paths.SNAPSHOT_FLEET_OUT

    def noise(k):
        cell, band, S, T = k
        p = os.path.join(root, cell, f'noise_{band}_{S}_median{"_1min" if T == "1min" else ""}.csv')
        try:
            with open(p, newline='') as f:
                return k, p, {(r.get('ts') or r.get('block_ts') or ''): r.get('admitted') for r in csv.DictReader(f)}
        except OSError:
            return k, p, None
    bad, why_rows, n_frames, n_rows = [], Counter(), 0, 0
    with ThreadPoolExecutor(6) as ex:                     # small reads on Lustre: at most 6 at once
        for k, p, tab in ex.map(noise, sorted(frames)):
            for ts, n in frames[k]:
                n_frames += 1
                n_rows += n
                why = ('no noise table' if tab is None else 'no row of the frame' if ts not in tab else
                       None if tab[ts] == '1' else f'admitted {tab[ts]!r}')
                if why:
                    why_rows[why] += n
                    bad.append(f'{"/".join(k)} {ts}: {n} member row(s), {why} ({p})')
    if bad:
        return False, sum(why_rows.values()), (f'{sum(why_rows.values())} member rows in {len(bad)} frames the search did not '
                                               f'admit ({dict(why_rows)}), e.g. ' + '; '.join(bad[:3]))
    return True, 0, (f'{n_rows} member rows in {n_frames} frames ({len(frames)} noise tables under {root}): every frame '
                     f'admitted by its search')


@content_test('snapshot_page_context', 'sidecar_per_panel')    # its own module name: tenmin_page_context has a sidecar_per_panel
def snapshot_sidecar_per_panel(path, sample=None, seed=0, **ctx):
    """Every panel (rank*.png of the tool's name pattern) in a seeded sample of the review folders of candidates/{V,I}
    (serve.SNAPSHOT_PCTX_SAMPLE_DIRS folders; all when fewer) has its <png>.page.json: ctx_lines = the tool's seven lines in order
    (hours searched or the forced run's view, global noise V / I, served detections I / V, scintillation, beam) and frame = [cell,
    band, Stokes, tier, ts] of the panel's own name and folder; with <run>/scintillation_index.csv present its line is not 'not
    computed' (the page context ran after the scintillation index). No sidecar of the tool stands without its panel. A sidecar
    another builder wrote is left as the tool leaves it (counted)."""
    import random
    from concurrent.futures import ThreadPoolExecutor
    n_want = sample or _S().SNAPSHOT_PCTX_SAMPLE_DIRS
    dirs = []
    for S in ('V', 'I'):
        base = os.path.join(path, 'candidates', S)
        if os.path.isdir(base):
            dirs += sorted((S, e.path) for e in os.scandir(base) if e.is_dir())
    if not dirs:
        return False, 0, 'no review folder under candidates/V or candidates/I'
    pick = dirs if len(dirs) <= n_want else random.Random(seed).sample(dirs, n_want)
    scint = os.path.exists(os.path.join(path, 'scintillation_index.csv'))

    def one(sd):
        S, d = sd
        bad, n, other = [], 0, 0
        names = os.listdir(d)
        for fn in names:
            m = SPCTX_PNG_RE.match(fn)
            if fn.endswith('.page.json') and not os.path.exists(os.path.join(d, fn[:-10] + '.png')):
                try:
                    if json.load(open(os.path.join(d, fn))).get('builder') == SPCTX_TOOL:
                        bad.append(f'{os.path.relpath(os.path.join(d, fn), path)}: sidecar without its panel')
                except (OSError, ValueError):
                    pass
            if not m:
                continue
            n += 1
            sc = os.path.join(d, fn[:-4] + '.page.json')
            try:
                obj = json.load(open(sc))
            except (OSError, ValueError) as e:
                bad.append(f'{os.path.relpath(sc, path)}: {type(e).__name__}')
                continue
            if obj.get('builder') != SPCTX_TOOL:
                other += 1
                continue
            lst, date, band, digits, one_ = m.groups()
            frame = [f'{lst}_{date}', band, S, '1min' if one_ else '10s', f'{digits[:8]}_{digits[8:]}']
            lines = obj.get('ctx_lines') or []
            if len(lines) != len(SPCTX_HEADS) or not all(str(l_).startswith(h) for l_, h in zip(lines, SPCTX_HEADS)):
                bad.append(f'{os.path.relpath(sc, path)}: ctx_lines {lines[:2]}...')
            elif obj.get('frame') != frame:
                bad.append(f'{os.path.relpath(sc, path)}: frame {obj.get("frame")} != {frame}')
            elif scint and lines[5].startswith(SPCTX_NO_SCINT):
                bad.append(f'{os.path.relpath(sc, path)}: scintillation "not computed" beside scintillation_index.csv')
        return n, bad, other
    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(one, pick))
    n, other = sum(r[0] for r in res), sum(r[2] for r in res)
    bad = [b for r in res for b in r[1]]
    if not n:
        return False, 0, f'no panel in {len(pick)} sampled review folders'
    return not bad, len(bad), ('; '.join(bad[:4]) if bad else
                               f'{n} panels in {len(pick)} of {len(dirs)} review folders (seed {seed}), each with its sidecar '
                               f'({other} written by another builder, kept)')


@content_test('snapshot_forced_page_context')
def frame_counts_pointer(path, view=None, **ctx):
    """The n_i_epoch / n_v_epoch sliders' input on a FORCED run (R-GREGG-20261114-NEPOCH-SLIDERS-PER-FRAME):
    <run>/frame_counts.json, written by page_context_snapshot.py --served-from VIEW, names a view other than the run (``view``
    when given: that one) and carries no tables of its own; that view's own frame_counts.json names itself and holds hour-cells,
    the Stokes/tiers held and a histogram per held Stokes/tier, and the view holds frame_counts_<S>_<tier>.csv.gz for each -
    every file the page code reads for this run (review_filters.py:262-284, which refuses a pointer it cannot read but falls
    back silently when the run's frame_counts.json is absent, :262-271: absent refuses here)."""
    fj = os.path.join(path, 'frame_counts.json')
    try:
        meta = json.load(open(fj))
    except (OSError, ValueError) as e:
        return False, None, f'frame_counts.json: {type(e).__name__}: {e}'
    bad = []
    if meta.get('builder') != SPCTX_TOOL:
        bad.append(f"builder {meta.get('builder')!r}")
    v = os.path.realpath(meta.get('view') or '')
    if not meta.get('view') or v == os.path.realpath(path):
        return False, None, (f"frame_counts.json names the view {meta.get('view')!r}: a forced run points at its "
                             f"transient-search view")
    if view and v != os.path.realpath(view):
        bad.append(f'names the view {v}, not the paired view {os.path.realpath(view)}')
    if 'hist' in meta:
        bad.append("a forced run's frame_counts.json carries tables of its own ('hist'): the page would not read its view")
    try:
        vj = json.load(open(os.path.join(v, 'frame_counts.json')))
    except (OSError, ValueError) as e:
        return False, None, f'the view {v}: frame_counts.json: {type(e).__name__}: {e}'
    if os.path.realpath(vj.get('view') or '') != v:
        bad.append(f"the view's frame_counts.json names {vj.get('view')!r}, not itself")
    held = sorted(vj.get('held') or ())
    if not vj.get('cells') or not held:
        bad.append(f"the view's frame_counts.json: {len(vj.get('cells') or ())} hour-cells, held {held}")
    for st in held:
        if not (vj.get('hist') or {}).get(st):
            bad.append(f'the view: {st} has no histogram')
        if not os.path.isfile(os.path.join(v, f'frame_counts_{st}.csv.gz')):
            bad.append(f'the view lacks frame_counts_{st}.csv.gz')
    return not bad, len(bad), ('; '.join(bad[:4]) if bad else
                               f'points at {v} (its own counts: {len(vj["cells"])} hour-cells, Stokes/tiers {held}, each with '
                               f'its histogram and table)')


@content_test('snapshot_forced_page_context', 'sidecar_per_panel')
def forced_sidecar_per_panel(path, view=None, **ctx):
    """Every panel of the forced run (rank*.png in EVERY review folder of candidates/{V,I}) has its sidecar with the tool's seven
    lines and its own frame (snapshot_page_context.sidecar_per_panel on all folders; scintillation_index.csv is required beside
    it, so its line is never 'not computed'), and every sidecar names, in its first line, the view frame_counts.json points at
    (``view`` when given): the counts printed under a panel and the sliders' counts come from one view (2026-11-24: the served
    generation-5 runs' sidecars name Run_SNAPCOMB_20261107, deleted 2026-11-18, while their frame_counts.json names
    Run_SNAPCOMB_20261116)."""
    if not os.path.isfile(os.path.join(path, 'scintillation_index.csv')):
        return False, None, 'no scintillation_index.csv: the panels\' scintillation line would read "not computed"'
    ok_, n, detail = snapshot_sidecar_per_panel(path, sample=10 ** 9)
    if not ok_:
        return ok_, n, detail
    try:
        v = view or json.load(open(os.path.join(path, 'frame_counts.json')))['view']
    except (OSError, ValueError, KeyError) as e:
        return False, None, f'frame_counts.json: {type(e).__name__}: {e}'
    want = f'{SPCTX_VIEW_LINE}{os.path.basename(os.path.realpath(v))}'
    other = Counter()
    for sc in glob.glob(os.path.join(path, 'candidates', '[VI]', '*', '*.page.json')):
        try:
            obj = json.load(open(sc))
        except (OSError, ValueError):
            continue                                  # counted by sidecar_per_panel
        if obj.get('builder') == SPCTX_TOOL and (obj.get('ctx_lines') or [''])[0] != want:
            other[(obj.get('ctx_lines') or [''])[0][:120]] += 1
    if other:
        return False, sum(other.values()), f'{sum(other.values())} sidecars do not read "{want}": {dict(other.most_common(3))}'
    return True, 0, f'{detail}; every sidecar names {os.path.basename(os.path.realpath(v))}'


def _pidx(path):
    return json.load(open(path))


def _shard_lines(path, man):
    """(parent, review_dir, stats, record text) of every line of every shard of the manifest at ``path``."""
    d = os.path.dirname(path)
    for parent, sh in sorted((man.get('shards') or {}).items()):
        with gzip.open(os.path.join(d, sh['file']), 'rt', encoding=man.get('encoding') or 'UTF-8', newline='\n') as f:
            for line in f:
                rd, stats, rec = line.rstrip('\n').split('\t', 2)
                yield parent, rd, stats, rec


SERVER_CATALOG_DIR = 'source_catalogs'      # classify_transients.py without --catalog-dir (the union table of the run)


def page_tables():
    """The survivors catalogs' directories a review page reads, relative to its run: THE PAGES' OWN DEFINITION - 'catalog' and
    'mchain_catalog' of every page of every tier in serve.PAGES, which the registration writes as --catalog-dir and
    --mchain-catalog-dir (plan.Page) - and the server's own directory without --catalog-dir."""
    return {SERVER_CATALOG_DIR} | {os.path.normpath(c[k]) for c in _S().PAGES.values() for k in ('catalog', 'mchain_catalog')
                                   if c.get(k)}


def builder_tables():
    """The per-tier tables the catalog step writes and the view stages read, source_catalogs_<Stokes>_<tier> of the deep and the
    10-minute run (serve.DEEP_SINGLES_TIERS, DEEP_FORK_TIERS, SUBLST_TIERS), without any a page reads (page_tables). Their
    review_dir is the catalog builder's own number (candidates/<band>/rankNNNN_...: lib/catalog/builder_grouping.py); the pages
    step numbers the folders again and enters the folder it wrote only in the tables the pages read, so these folders never
    existed (2026-12-22, read-only: 0 of the 10,931 rows of Run_P3S5's eight per-tier tables and 0 of the 30,312 of Run_SLSTB's
    four have one, all 15,944 and 68,729 rows of the tables a page reads do)."""
    S = _S()
    return {f'source_catalogs_{ST}_{t}' for ST in 'VI'
            for t in (*S.DEEP_SINGLES_TIERS, *S.DEEP_FORK_TIERS, *S.SUBLST_TIERS)} - page_tables()


def registered_tables(run, d=None):
    """{table, relative to its run: [page ids]} the REGISTERED pages of ``run`` read (the entries of registry.json and
    registered_pages.json of the two-port registry ``d``, default serve.TWO_PORT_DIR, whose --run has this run's name: a page is
    registered on the run's pointer, not on a version of it). No registry file: no page is registered."""
    from exopipe.phase3.lib.serve import register
    from exopipe.phase3.lib.serve.procs import argv_value
    out = defaultdict(set)
    for f in register.files(d or _S().TWO_PORT_DIR)[:2]:
        for e in register._load(f)['pages']:
            argv = e.get('argv') or []
            r = argv_value(argv, '--run')
            if not r or os.path.basename(os.path.normpath(r)) != os.path.basename(os.path.normpath(run)):
                continue
            for c in (argv_value(argv, '--catalog-dir') or os.path.join(r, SERVER_CATALOG_DIR),
                      argv_value(argv, '--mchain-catalog-dir')):
                if c:
                    out[os.path.relpath(c, r)].add(e.get('id') or '?')
    return {t: sorted(p) for t, p in out.items()}


def _page_catalogs(run):
    """The survivors catalogs of the tables a page reads (page_tables), as they stand in ``run``."""
    return [c for t in page_tables() for c in glob.glob(os.path.join(run, t, '*_sources_survivors.csv'))]


def _catalog_dirs(man, run):
    """(read, own) review_dirs of the survivors catalogs the manifest records: ``read`` those whose folder a page may open -
    every catalog but builder_tables(), so a table nobody declared counts as read, and any of those a page's table is a
    symbolic link to; ``own`` {review_dir: table} the per-tier tables' other ones."""
    tables, read, own = builder_tables(), set(), {}
    linked = {os.path.realpath(c) for c in _page_catalogs(run)}
    for c in sorted(man.get('catalogs') or {}):
        t = os.path.relpath(os.path.dirname(c), os.path.realpath(run))
        if os.path.realpath(c) in linked:
            t = None                                   # a page reads this file, whatever its directory is called
        for r in _rows(c):
            if r.get('review_dir') and t in tables:
                own[r['review_dir']] = t
            elif r.get('review_dir'):
                read.add(r['review_dir'])
    return read, {rd: t for rd, t in own.items() if rd not in read}


@content_test('detections_index')
def manifest_current(path, run=None, **ctx):
    """<run>/page_index/manifest.json is what the review server takes as current (classify_transients._page_index): format
    serve.PAGE_INDEX_FORMAT; run_dir = this run; no unreadable folder; every shard file present with its recorded sha256, the
    shards' folder and detection-row counts summing to the manifest's; every survivors catalog recorded (at least one) unchanged
    (size, mtime_ns); no DIRTY marker newer than the build's start."""
    import hashlib
    try:
        man = _pidx(path)
    except (OSError, ValueError) as e:
        return False, None, f'manifest: {type(e).__name__}: {e}'
    d, bad = os.path.dirname(path), []
    run = run or os.path.dirname(d)
    if man.get('format') != _S().PAGE_INDEX_FORMAT:
        bad.append(f"format {man.get('format')} != {_S().PAGE_INDEX_FORMAT}")
    if os.path.realpath(man.get('run_dir') or '') != os.path.realpath(run):
        bad.append(f"run_dir {man.get('run_dir')}")
    if man.get('n_errors'):
        bad.append(f"{man['n_errors']} unreadable folders")
    sh = man.get('shards') or {}
    for parent, e in sorted(sh.items()):
        h = hashlib.sha256()
        try:
            with open(os.path.join(d, e['file']), 'rb') as f:
                for b in iter(lambda: f.read(1 << 22), b''):
                    h.update(b)
        except OSError as x:
            bad.append(f"{e['file']}: {type(x).__name__}")
            continue
        if h.hexdigest() != e.get('sha256'):
            bad.append(f"{e['file']} ({parent}): sha256 differs")
    for k in ('n_folders', 'n_det_rows'):
        if sum(int(e.get(k) or 0) for e in sh.values()) != man.get(k):
            bad.append(f'shard {k} do not sum to {man.get(k)}')
    cats = man.get('catalogs') or {}
    if not cats:
        bad.append('no catalog recorded')
    for c, e in sorted(cats.items()):
        try:
            st = os.stat(c)
        except OSError:
            bad.append(f'{os.path.basename(c)} missing')
            continue
        if [st.st_size, st.st_mtime_ns] != [e.get('size'), e.get('mtime_ns')]:
            bad.append(f'{os.path.relpath(c, run)} changed since the index')
    dirty = os.path.join(d, 'DIRTY')
    if os.path.exists(dirty) and os.stat(dirty).st_mtime_ns > int(man.get('started_ns') or 0):
        bad.append(f'DIRTY newer than the build: {open(dirty).read().strip()[:120]}')
    return not bad, len(bad), ('; '.join(bad[:4]) if bad else
                               f"{man.get('n_folders')} folders, {man.get('n_det_rows')} detection rows in {len(sh)} shards (sha256 "
                               f"equal), {len(cats)} catalogs unchanged, built {man.get('created_utc')}")


@content_test('detections_index')
def folders_cover_catalogs(path, run=None, registry=None, **ctx):
    """The page finds every source's folder in the index: every review_dir of the survivors catalogs the manifest records is a
    folder of the index, recorded as a directory (record d true), once. The catalog step's per-tier tables (builder_tables) name
    folders that no page opens and that need not exist: theirs are indexed too, and recorded as the disk has them (d true if and
    only if the folder is there). The tables a page reads are the pages' own definition (page_tables): one of this run that the
    manifest does not record fails, and so does a table that a registered page of this run reads (registered_tables) and the
    definition does not name."""
    try:
        man = _pidx(path)
    except (OSError, ValueError) as e:
        return False, None, f'manifest: {type(e).__name__}: {e}'
    run = run or os.path.dirname(os.path.dirname(path))
    try:
        known = page_tables()
        undeclared = [f'{t} (page {", ".join(p)})' for t, p in sorted(registered_tables(run, registry).items()) if t not in known]
    except Exception as e:                                     # noqa: BLE001  the registry cannot be read: which pages read what is unknown
        return False, None, f'the registered pages of the run: {type(e).__name__}: {e}'
    cats = {os.path.realpath(c) for c in man.get('catalogs') or {}}
    unrecorded = sorted(os.path.relpath(c, run) for c in _page_catalogs(run) if os.path.realpath(c) not in cats)
    want, own = _catalog_dirs(man, run)
    seen, dup, notdir, absent, wrong = set(), 0, [], Counter(), []
    for _, rd, _, rec in _shard_lines(path, man):
        dup += rd in seen
        seen.add(rd)
        if rd not in want and rd not in own:
            continue
        isdir = rec.startswith('{"d":true') or json.loads(rec).get('d') is True
        if rd in want:
            if not isdir:
                notdir.append(rd)
        elif isdir != os.path.isdir(os.path.join(run, rd)):
            wrong.append(rd)
        elif not isdir:
            absent[own[rd]] += 1
    miss = sorted((want | set(own)) - seen)
    bad = ([f'a registered page reads a table that no page of serve.PAGES names: {undeclared[:3]}'] if undeclared else []) + \
          ([f'{len(unrecorded)} catalogs a page reads are not in the index, e.g. {unrecorded[:2]}'] if unrecorded else []) + \
          ([f'{len(miss)} catalog folders not indexed, e.g. {miss[:2]}'] if miss else []) + \
          ([f'{len(notdir)} recorded as not a folder, e.g. {notdir[:2]}'] if notdir else []) + \
          ([f'{len(wrong)} folders of the per-tier tables recorded other than the disk has them, e.g. {wrong[:2]}'] if wrong else []) + \
          ([f'{dup} folders indexed twice'] if dup else [])
    return not bad, len(bad), ('; '.join(bad) if bad else
                               f'{len(want)} catalog folders, all indexed as folders ({len(seen)} folders indexed)' +
                               (f'; {sum(absent.values())} folders named only by the per-tier tables, which no page reads, do not '
                                f'exist ({", ".join(f"{t} {n}" for t, n in sorted(absent.items()))})' if absent else ''))


@content_test('detections_index')
def records_current(path, sample=None, seed=0, **ctx):
    """A seeded sample of the folders the pages read (serve.PAGE_INDEX_RECHECK; not those that only the per-tier tables name:
    _catalog_dirs) read again here: each folder's stats now (detections.csv [size, mtime_ns], each .png's, the .png names in
    sorted order - classify_transients._pidx_stats) equal the recorded stats, and the recorded detections.csv text equals the
    file's: the page uses those records as they are. A folder that is not there fails."""
    import random
    try:
        man = _pidx(path)
    except (OSError, ValueError) as e:
        return False, None, f'manifest: {type(e).__name__}: {e}'
    run = os.path.dirname(os.path.dirname(path))
    want = sorted(_catalog_dirs(man, run)[0])
    if not want:
        return False, 0, 'no catalog folder'
    pick = set(want if len(want) <= (sample or _S().PAGE_INDEX_RECHECK) else
               random.Random(seed).sample(want, sample or _S().PAGE_INDEX_RECHECK))
    got = {rd: (stats, rec) for _, rd, stats, rec in _shard_lines(path, man) if rd in pick}
    bad = []
    for rd in sorted(pick):
        if rd not in got:
            bad.append(f'{rd}: not indexed')
            continue
        d = os.path.join(run, rd)
        dc = os.path.join(d, 'detections.csv')
        try:
            names = [fn for fn in sorted(os.listdir(d)) if '.png' in fn]
            cs = [os.stat(dc).st_size, os.stat(dc).st_mtime_ns] if os.path.exists(dc) else None
            now = [cs, [[os.stat(os.path.join(d, fn)).st_size, os.stat(os.path.join(d, fn)).st_mtime_ns] for fn in names], names]
        except OSError as e:
            bad.append(f'{rd}: cannot be read now ({type(e).__name__})')
            continue
        stats, rec = json.loads(got[rd][0]), json.loads(got[rd][1])
        if stats != now:
            bad.append(f'{rd}: stats changed since the index')
        elif rec.get('t') != (open(dc, encoding=man.get('encoding') or 'UTF-8').read() if cs else None):
            bad.append(f'{rd}: detections.csv text differs from its record')
    return not bad, len(bad), ('; '.join(bad[:4]) if bad else
                               f'{len(pick)} of {len(want)} catalog folders (seed {seed}) re-read: stats and detections.csv text '
                               f'equal to their records')


@content_test('stopped_page')
def not_listening(path, **ctx):
    """Every stopped pid is gone and no review server is on the port."""
    from exopipe.phase3.lib.serve import procs
    rec = _rec(path)
    alive = [s['pid'] for s in rec.get('stopped', []) if procs.alive(s['pid'])]
    on = [s['pid'] for s in procs.review_servers() if s['port'] == str(rec['port'])]
    ok = not alive and not on
    return ok, len(alive) + len(on), (f'port {rec["port"]}: no review server' if ok else
                                      f'still alive {alive}; review servers on the port {on}')


# =====================================================================================================================
# sublst_cumulative
# =====================================================================================================================
def _snr_of(r):
    """sublst_cumulative.py:66-70."""
    for k in ('best_snr', 'snr', 'det_snr'):
        try:
            return abs(float(r.get(k) or 'nan'))
        except ValueError:
            pass
    return 0.0


@content_test('master_identity_record')
def master_identity_superseded(path, stokes=None, **ctx):
    """The 10-minute master identity's record (B/source_catalogs/master_identity_<S>.csv, written by production's
    sublst_master_identity.py in the sub-LST build, G13; R-GREGG-20261117-TENMIN-MASTER-IDENTITY-BEFORE-RELEASE1), read against
    the build's own catalogs (survivors of B/source_catalogs_<S>_sb / _wb): every recorded identity maps to ONE master; every
    master holds two or more recorded identities; every master is an identity of the build, named by the J-name (source_id) of
    one of its own rows; no superseded identity (a recorded identity other than its master) is left in any file the script
    relabels (every CSV of source_catalogs_<S>_sb / _wb with an identity_id column, and pages_input_<S>_<sb|wb>.csv)."""
    S = stokes or os.path.basename(path)[len('master_identity_'):-len('.csv')]
    B = os.path.dirname(os.path.dirname(os.path.abspath(path)))
    with open(path, newline='') as f:
        rd = csv.DictReader(f)
        if not {'master_identity', 'identity_id'} <= set(rd.fieldnames or ()):
            return False, None, f'columns {rd.fieldnames} lack master_identity / identity_id'
        rec = list(rd)
    bad = [f'identity {i} recorded {n} times' for i, n in Counter(r['identity_id'] for r in rec).items() if n > 1]
    size = Counter(r['master_identity'] for r in rec)
    bad += [f'master {m} holds {n} identity' for m, n in size.items() if n < 2]
    sources = defaultdict(set)
    for t in ('sb', 'wb'):
        for p in sorted(glob.glob(os.path.join(B, f'source_catalogs_{S}_{t}', '*_sources_survivors.csv'))):
            with open(p, newline='') as f:
                for r in csv.DictReader(f):
                    sources[r['identity_id']].add(r['source_id'])
    bad += [f'master {m} is not an identity of the build' for m in size if m not in sources]
    bad += [f'master {m} is not the J-name of one of its rows' for m in size if m in sources and m not in sources[m]]
    # every file the script relabels (sublst_master_identity.py:123-125): each CSV of source_catalogs_<S>_sb / _wb with an
    # identity_id column (survivors, members, ...) and source_catalogs/pages_input_<S>_<sb|wb>.csv, which the pages read
    old = {r['identity_id'] for r in rec if r['identity_id'] != r['master_identity']}
    files = sorted(glob.glob(os.path.join(B, f'source_catalogs_{S}_[sw]b', '*.csv')) +
                   glob.glob(os.path.join(B, 'source_catalogs', f'pages_input_{S}_[sw]b.csv')))
    for p in files:
        with open(p, newline='') as f:
            rd = csv.DictReader(f)
            if 'identity_id' not in (rd.fieldnames or ()):
                continue
            left = sorted({r['identity_id'] for r in rd} & old)
        bad += [f'superseded identity {i} still in {os.path.relpath(p, B)}' for i in left[:3]]
    val = dict(masters=len(size), merged_identities=len(rec))
    return not bad, val, ('; '.join(map(str, bad[:5])) if bad else
                          f'{len(rec)} served identities merged into {len(size)} masters; none left in the build')


@content_test('sublst_cumulative')
def merge_invariants(path, lst_runs_root=None, recounted=False, **ctx):
    """Every LST merged (from master_catalog.csv cand_ids) has its page directories in candidates/; pertie_detections.csv
    one row per cand_id; master_catalog.csv carries pos_kind; survivors one row per (source_id, band), the largest |best
    SNR| over the LST runs (sublst_cumulative.py:22-26, 74-104); ``recounted`` (the build stage's word: not a parity build, one
    multiples rule): n_det of a survivors row = its detections in the merged members (sublst_build.recount)."""
    S = _S()
    B = os.path.abspath(path)
    from exopipe.phase3.lib.serve.plan import run_root
    root = lst_runs_root or run_root('sublst')
    bad = []
    mc = os.path.join(B, 'master_catalog.csv')
    if not os.path.exists(mc):
        return False, None, 'no master_catalog.csv'
    with open(mc, newline='') as f:
        rd = csv.DictReader(f)
        if 'pos_kind' not in (rd.fieldnames or []):
            bad.append('master_catalog.csv has no pos_kind column')
        lsts = sorted({r['cand_id'].split('_')[1] for r in rd if r.get('cand_id', '').count('_') >= 2})
    runs = [(l, os.path.join(root, S.SUBLST_LST_RUN.format(hh=l[:-1]))) for l in lsts]
    for l, R in runs:
        for S_ in 'IV':
            src = os.path.join(R, 'candidates', S_)
            if not os.path.isdir(src):
                continue
            have = set(os.listdir(os.path.join(B, 'candidates', S_))) if os.path.isdir(os.path.join(B, 'candidates', S_)) else set()
            miss = [x for x in os.listdir(src) if x not in have]
            if miss:
                bad.append(f'{l}: {len(miss)} {S_} page directories not merged, e.g. {miss[0]}')
    pt = os.path.join(B, 'pertie_detections.csv')
    if os.path.exists(pt):
        c = Counter(r['cand_id'] for r in _rows(pt))
        dup = [k for k, v in c.items() if v > 1]
        if dup:
            bad.append(f'pertie_detections.csv: {len(dup)} cand_ids twice, e.g. {dup[0]}')
    else:
        bad.append('no pertie_detections.csv')
    for S_ in 'VI':
        for t in S.SUBLST_TIERS:
            for p in glob.glob(os.path.join(B, f'source_catalogs_{S_}_{t}', '*_sources_survivors.csv')):
                rr = _rows(p)
                kc = Counter((r['source_id'], r['band']) for r in rr)
                if any(v > 1 for v in kc.values()):
                    bad.append(f'{os.path.relpath(p, B)}: a (source_id, band) twice')
                best = {}
                for l, R in runs:
                    q = os.path.join(R, f'source_catalogs_{S_}_{t}', os.path.basename(p))
                    if os.path.exists(q):
                        for r in _rows(q):
                            k = (r.get('source_id', ''), r.get('band', ''))
                            best[k] = max(best.get(k, 0.0), _snr_of(r))
                if recounted:
                    mp = p[:-len('_sources_survivors.csv')] + '_source_members.csv'
                    mem = defaultdict(set)
                    for r in _rows(mp) if os.path.exists(mp) else ():
                        mem[(r['source_id'], r['band'])].add(r['cand_id'])
                    off = [r['source_id'] for r in rr if r['n_det'] != str(len(mem.get((r['source_id'], r['band']), ())))]
                    if off:
                        bad.append(f'{os.path.relpath(p, B)}: n_det of {len(off)} rows is not their number of detections, '
                                   f'e.g. {off[0]}')
                low = [k for r in rr for k in [(r['source_id'], r['band'])] if k in best and _snr_of(r) < best[k]]
                if low:
                    bad.append(f'{os.path.relpath(p, B)}: {len(low)} rows not the largest |SNR| of their key')
    return not bad, len(bad), '; '.join(bad[:3]) if bad else f'{len(lsts)} LSTs merged ({" ".join(lsts)}), invariants hold'


@content_test('sublst_cumulative')
def figures(path, **ctx):
    """Every identity with n_det > 1 in source_catalogs/localizations.csv has localization_figs/<id>.png and .key
    (sublst_cumulative.sh:43-60; G9)."""
    lp = os.path.join(path, 'source_catalogs', 'localizations.csv')
    if not os.path.exists(lp):
        return False, None, 'no source_catalogs/localizations.csv'
    multi = [r['identity_id'] for r in _rows(lp) if int(r['n_det']) > 1]
    miss = [i for i in multi if not (os.path.exists(os.path.join(path, 'localization_figs', f'{i}.png'))
                                     and os.path.exists(os.path.join(path, 'localization_figs', f'{i}.key')))]
    return not miss, len(miss), f'{len(multi)} multi-detection identities, all with a figure' if not miss else \
        f'{len(miss)} of {len(multi)} without figure/key, e.g. {miss[:3]}'


def candidates_listing(run):
    """`find candidates -mindepth 2 -maxdepth 3` from the run directory (sublst_catalog_publish.sh:104), made in process."""
    out = []
    base = os.path.join(run, 'candidates')
    for S_ in sorted(os.listdir(base)) if os.path.isdir(base) else []:
        d1 = os.path.join(base, S_)
        if not os.path.isdir(d1):
            continue
        for pid in sorted(os.listdir(d1)):
            out.append(f'candidates/{S_}/{pid}')
            d2 = os.path.join(d1, pid)
            if os.path.isdir(d2):
                out.extend(f'candidates/{S_}/{pid}/{f}' for f in sorted(os.listdir(d2)))
    return out


SERVED_KEEP_RUNNER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'catalog', 'wraps',
                                  'sublst_reserve_test_served_keep.py')


def served_keep_env(path, pin=None):
    """The KEEP wrap's env for the run ``path``: its own deep-omission record (tenmin_removals.BuildOmission: the copy
    deep_omission.csv and its sha256, ``pin`` when given), or the problem that makes it unusable (every refusal stands)."""
    from exopipe.phase3.lib.serve import tenmin_removals as TR
    om = TR.BuildOmission(path, pin)
    if om.problem is not None:
        return {'EXOPIPE3_SERVED_KEEP_PROBLEM': om.problem}
    return {'EXOPIPE3_SERVED_KEEP_TABLE': os.path.join(path, TR.OMISSION_TABLE), 'EXOPIPE3_SERVED_KEEP_SHA256': om.sha256}


@content_test('sublst_cumulative')
def served_tests_c_d(path, with_served_tests=True, **ctx):
    """sublst_reserve_test_served.py (in place) on the run with a listing made in process: SERVED-TEST PASS. It runs
    through lib/catalog/wraps/sublst_reserve_test_served_keep.py: check C's tier rule 3 honors the deep omission's KEEP of
    the run's own record, as tier_rules and the catalog's tier rule 3 do (review of PR 295, blocker 1); the rest is
    production's."""
    if not with_served_tests:
        return True, None, 'n/a: tests (c)+(d) run on the swapped-in run (verify), as production (sublst_catalog_publish.sh:101-108)'
    from exopipe.phase3.lib.serve import scripts
    S = _S()
    fd, lst = tempfile.mkstemp(prefix='exopipe3_sublst_listing_', suffix='.txt')
    try:
        with os.fdopen(fd, 'w') as f:
            f.write('\n'.join(candidates_listing(path)) + '\n')
        res = scripts.run_through(SERVED_KEEP_RUNNER, 'sublst_served_test',
                                  [path, lst, '--old-lsts', ' '.join(S.SUBLST_SERVED_TEST_OLD_LSTS)],
                                  env=served_keep_env(path, ctx.get('omission_sha256')), refusal_codes=(1, 2))
    finally:
        os.unlink(lst)
    line = next((l for l in res.tail.splitlines() if l.startswith('SERVED-TEST')), scripts.last_line(res.tail))
    keep = next((l for l in res.tail.splitlines() if l.startswith('KEEP-WRAP: ') and 'lookups' in l), '')
    return res.rc == 0 and 'PASS' in line, res.rc, line + (f' ({keep[len("KEEP-WRAP: "):]})' if keep else '')


# =====================================================================================================================
# review_copy
# =====================================================================================================================
# files serve itself writes into the review copy after the copy (not part of the byte comparison): the exclusion gate's
# outputs (snapshot_serve_exclusion_gate.py:86-104), the localization outputs (snapshot_localize_tiers.sh: per-tier dirs and
# astrometry.png in page dirs), the journal / carry files and the server logs
DST_WRITES = ('serve_exclusion_check.txt', 'serve_exclusion_refusals.csv', 'source_catalogs_loc_*', 'source_catalogs_*_locin_*',
              'astrometry.png', 'judgements', 'classify_*.log')


@content_test('review_copy')
def byte_copy(path, source=None, **ctx):
    """`rsync -anc` from the source to the copy lists nothing (SNAPSHOT_COPY_EXCLUDE and the files serve writes into the
    copy aside; defect R7: the copy was unchecked)."""
    if not source:
        return False, None, 'no source given (the step passes source=<chain run>; verify: --set is not enough)'
    ex = []
    for x in tuple(_S().SNAPSHOT_COPY_EXCLUDE) + DST_WRITES:
        ex += ['--exclude', x]
    p = subprocess.run(['rsync', '-anc', '--out-format=%n'] + ex + [source.rstrip('/') + '/', path.rstrip('/') + '/'],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=_S().LEGACY_TIMEOUT_S)
    diff = [l for l in p.stdout.decode('utf-8', 'replace').splitlines() if l.strip() and not l.endswith('/')]
    ok = p.returncode == 0 and not diff
    return ok, len(diff), (f'byte-identical to {source}' if ok else f'rsync rc {p.returncode}; {len(diff)} files differ, '
                                                                     f'e.g. {diff[:3]}')


@content_test('review_copy')
def no_excluded_rows(path, **ctx):
    """No CSV row of the run (judgements excepted) lies on a cell-band excluded by data_decisions.csv read now
    (core.exclusions; the same keying as snapshot_serve_exclusion_gate.py). Read-only."""
    from exopipe.phase3.lib.serve import exclusion_gate
    scan = exclusion_gate.scan_snapshot_run(path)
    return not scan.hits, len(scan.hits), scan.summary()


# =====================================================================================================================
# exclusion_check (the serve-time exclusion gate's pass file: <run>/serve_exclusion_check.txt of the in-place gate, or
# serve's own <out>/_records/serve/gates/<run>_<what>.txt)
# =====================================================================================================================
@content_test('serve_go')
def serve_go_passed(path, **ctx):
    """G27's record (lib/serve/snapshot_copy.go_unit): the first line says SERVE-GO PASS, and every go file it names - read
    again NOW - is non-empty and names the view as a whole token (a go withdrawn or rewritten since fails)."""
    with open(path) as f:
        lines = [ln.rstrip('\n') for ln in f]
    if not lines or not lines[0].startswith('SERVE-GO PASS'):
        return False, None, (lines[0][:160] if lines else 'empty file')
    bad, n = [], 0
    for ln in lines[1:]:
        m = re.match(r'^go (\S+) names (\S+)$', ln)
        if not m:
            continue
        n += 1
        try:
            text = open(m.group(1), errors='replace').read()
        except OSError as e:
            bad.append(f'{m.group(1)}: {e}')
            continue
        if not re.search(r'(?<![A-Za-z0-9_])%s(?![A-Za-z0-9_])' % re.escape(m.group(2)), text):
            bad.append(f'{m.group(1)} no longer names {m.group(2)}')
    return not bad, n, ('; '.join(bad) if bad else f'{lines[0][:100]}; {n} go file name(s) re-read now')


@content_test('exclusion_check')
def gate_passed(path, run=None, **ctx):
    """The file says EXCLUSION-GATE PASS, and - when the run directory is known (ctx run=) - core.exclusions, reading
    data_decisions.csv NOW, finds no row of the run on an excluded cell-band (snapshot keying)."""
    with open(path) as f:
        first = f.readline().strip()
    if not first.startswith('EXCLUSION-GATE PASS'):
        return False, None, first[:160] or 'empty file'
    if run:
        from exopipe.phase3.lib.serve import exclusion_gate
        scan = exclusion_gate.scan_snapshot_run(run)
        if scan.hits:
            return False, len(scan.hits), f're-read now: {scan.summary()}'
        return True, 0, f'{first[:100]}; re-read now: 0 rows on excluded cell-bands'
    return True, None, first[:160]


# ---- fp_filters: the false-positive filters of a served snapshot view (lib/serve/fp_filters.py, stage hides of --family comb) ----
@content_test('fp_filters')
def fp_filters_contract(path, rows=None, **ctx):
    """fp_filters.csv with its fp_filters.json beside it as the pages read them (review_filters.py:333-358; a file the page cannot
    read is dropped by the page silently): categories fp_c_* with states, labels and help, default_off within the states; the
    header cand_id, ra, dec + the categories; every cell empty or one of its category's states, every row with a state, one row
    per (cand_id, ra, dec to 4 decimals); with ``rows`` (the step's own count), exactly that many rows."""
    from exopipe.phase3.lib.serve import fp_filters
    ok, n, detail = fp_filters.check_files(path)
    if ok and rows is not None and n != rows:
        return False, n, f'{n} rows read back, the step wrote {rows}'
    return ok, n, detail
