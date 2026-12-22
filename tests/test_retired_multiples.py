#!/usr/bin/env python3
"""Tests of the retirement of the deep multiples pages under the one multiples rule (lib/serve/retired.py; Gregg 2026-10-27):
data-free, plain checks, runnable with python, under a minute. Each run works in a new temp directory and leaves it there.

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_retired_multiples.py

1. the plan: a deep publish has the two main pages, each with the multiples chain and no second catalog; a parity serve and
   MULTIPLES_RULE 'production' keep the four pages; a retired page named by --pages refuses;
2. the chain: every flagged multiple of the page's queue, in queue order, written with the header its content tests know; a
   catalog without the flag, or a multiple in no queue entry, refuses; the content test refuses a chain short or in excess;
3. the version: the views stage removes every product of the fork from the snapshot, only from it, and refuses a link out of
   it, a subdirectory, and a publish that leaves the other main page on the fork's chain; the seal refuses a leftover;
4. the served-removals gate: a retired source on the main page is no loss, one below 7 sigma leaves by the ruling, any other
   refuses until an approval names it;
5. the registry: one change registers the main pages and takes the retired ones out of the registry, the registered and the
   pinned entries; the former entry registered again brings the page back;
6. the two-port server: an old link (by path or by port) gets a page naming the successor, a source link its position; a label
   posted to it is recorded nowhere;
7. the hub rows of the retired pages leave.
"""
import argparse
import csv
import io
import json
import os
import sys
import tempfile
import types
from contextlib import redirect_stdout

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TMP = tempfile.mkdtemp(prefix='exopipe3_tests_retired_multiples_')

from exopipe.phase3.config import CFG                                               # noqa: E402
from exopipe.phase3.core.record import Refusal, Run                                  # noqa: E402
from exopipe.phase3.lib.serve import deep, flow, plan as planmod, queues, register, retired, tests as content  # noqa: E402
from exopipe.phase3.lib.serve import two_port as TP, views                          # noqa: E402
from exopipe.phase3.lib.serve import served_removals as SR                           # noqa: E402

N, FAILED = [0], []


def check(what, ok, detail=''):
    N[0] += 1
    print(f'{"ok  " if ok else "FAIL"}  {what}' + ('' if ok else f'  {str(detail)[:1500]}'), flush=True)
    if not ok:
        FAILED.append(what)
        assert 'PYTEST_CURRENT_TEST' not in os.environ, what          # run as a script the checks are counted at the end


def refusal(fn, *a, **k):
    try:
        fn(*a, **k)
    except Refusal as e:
        return str(e)
    return ''


def write(p, text):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w') as f:
        f.write(text)
    return p


class patched:
    """Attributes set for a block: (object, name, value) ..."""

    def __init__(self, *kv):
        self.kv = kv

    def __enter__(self):
        self.old = [(o, k, getattr(o, k)) for o, k, _ in self.kv]
        for o, k, v in self.kv:
            setattr(o, k, v)

    def __exit__(self, *a):
        for o, k, v in self.old:
            setattr(o, k, v)


def ns(**kw):
    base = dict(tier='deep', run_label='P3SX', port_offset=0, pages=None, stokes=None, lsts=None, label=None, source=None,
                family=None, forced_tag=None, restart=None, stop=None, carry_from=None, no_hub=False,
                forced_refresh_siblings=False)
    return argparse.Namespace(**dict(base, **kw))


def rule(value):
    return patched((CFG.catalog_grouping, 'MULTIPLES_RULE', value))


# ------------------------------------------------------------------------------------------------------------------------
# 1. the plan
# ------------------------------------------------------------------------------------------------------------------------


def test_plan():
    from exopipe.phase3.lib.serve import scripts
    with patched((scripts, 'ops_root', lambda: '/x/ops'), (scripts, 'interpreter', lambda key='default': sys.executable)):
        plan_checks()


def plan_checks():
    out = os.path.join(CFG.paths.PRODUCTION_ROOTS[0], 'exopipe3_test_never_written')      # a plan writes nothing
    make = lambda **kw: planmod.make(ns(**kw), out)
    p = make()
    check('the configured rule is one-rule, and a publish into a production root is not a parity serve',
          CFG.catalog_grouping.MULTIPLES_RULE == 'one-rule' and not p.parity, (CFG.catalog_grouping.MULTIPLES_RULE, p.parity))
    check('a deep publish has the pages V and I; V-multi and I-multi are retired', [pg.key for pg in p.pages] == ['V', 'I']
          and [(pg.key, pg.port, pg.twin) for pg in p.retired] == [('V-multi', 8772, 8793), ('I-multi', 8773, 8794)]
          and not [pg for pg in p.all_pages if pg.key in ('V-multi', 'I-multi')], ([pg.key for pg in p.pages], p.retired))
    a = {pg.key: p.argv(pg, 'UTC') for pg in p.pages}
    check('each main page reads its multiples chain and no second catalog',
          all(x[x.index('--mchain-queue') + 1].endswith(f'/judgements/queue_p3s3_{k}_multi.txt')
              and '--mchain-catalog-dir' not in x for k, x in a.items()), a)
    why = refusal(make, pages='V-multi')
    check('--pages V-multi refuses, naming the page that holds its sources', 'retired under the one multiples rule' in why
          and 'on page V' in why, why)
    with rule('production'):
        q = make()
    check("MULTIPLES_RULE 'production': the four pages, nothing retired, the chain's second catalog",
          [pg.key for pg in q.pages] == ['V', 'I', 'V-multi', 'I-multi'] and q.retired == []
          and '--mchain-catalog-dir' in q.argv(q.pages[0], 'UTC'), [pg.key for pg in q.pages])
    r = planmod.make(ns(port_offset=20000), f'{TMP}/parity')
    check('a parity serve keeps the four pages (it reproduces production\'s)', r.parity and r.retired == []
          and [pg.key for pg in r.pages] == ['V', 'I', 'V-multi', 'I-multi']
          and '--mchain-catalog-dir' in r.argv(r.pages[0], 'UTC'), [pg.key for pg in r.pages])
    check('the plan of another tier retires nothing', make(tier='sublst', run_label=None, lsts='05h').retired == [])
    check('the class entry of the page table is unchanged by a plan (its mchain_catalog stays for a parity serve)',
          'mchain_catalog' in CFG.serve.PAGES[('deep', 'V')] and 'mchain_catalog' in CFG.serve.PAGES[('deep', 'I')])
    check('the hub rows that leave: the multiples tier only', deep._hub_remove(p) == ('1-hour-multiples',)
          and deep._hub_remove(r) == (), deep._hub_remove(p))


# ------------------------------------------------------------------------------------------------------------------------
# 2. a small deep run and its chain
# ------------------------------------------------------------------------------------------------------------------------
# main sources: (Stokes, tier, band, source id, members [(cand_id, S/N)], multiple, the served identity)
MAIN = [('V', 'wb', 'Red', 'J0001+0001', [('VD_1', 9.0), ('VD_2', -8.0)], '1'),
        ('V', 'sb', '23MHz', 'J0002+0002', [('VD_3', 7.5)], '0'),
        ('V', 'sb', '23MHz', 'J0003+0003', [('VD_4', 7.1), ('VD_5', 7.2)], '1'),
        ('I', 'wb', 'Green', 'J0004+0004', [('ID_6', 12.0), ('ID_7', 8.0)], '1'),
        ('I', 'sb', '27MHz', 'J0005+0005', [('ID_8', 7.4)], '0')]
# the served fork: (catalog directory, band, source id, members)
FORK = [('views/source_catalogs_V_multi', 'Red', 'J0001+0001', [('VD_1', 9.0), ('VD_2', -8.0)]),        # same id
        ('source_catalogs_V_fwb', 'Red', 'J0001+0001', [('VD_1', 9.0), ('VD_2', -8.0)]),
        ('views/source_catalogs_V_multi', '23MHz', 'J0003+0004', [('VD_4', 7.1), ('VF_1', 7.7)]),       # other id, short of one
        ('views/source_catalogs_I_multi', 'Green', 'J0050+0050', [('IF_1', 5.5), ('IF_2', 6.9)]),        # below 7 sigma
        ('views/source_catalogs_I_multi', 'Green', 'J0060+0060', [('IF_3', 5.5), ('IF_4', 7.0)])]        # one at 7: other
PAGE_ID = {'J0001+0001': 'J0001+0001_05h_2025-01-01_Red', 'J0002+0002': 'J0002+0002_05h_2025-01-01_23MHz',
           'J0003+0003': 'J0003+0003_05h_2025-01-01_23MHz', 'J0004+0004': 'J0004+0004_05h_2025-01-01_Green',
           'J0005+0005': 'J0005+0005_05h_2025-01-01_27MHz'}


def table(path, cols, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)


def add_catalog(d, band, sources, **cols):
    """Survivors and member files of ``sources`` [(source id, members, {column: value})] in ``d``."""
    table(f'{d}/{band}_sources_survivors.csv', ['source_id', 'band', 'ra', 'dec', 'review_dir', 'identity_id'] + sorted(cols) +
          sorted({k for _, _, x in sources for k in x}),
          [dict(dict(source_id=s, band=band, ra=f'{10 + i}.5', dec=f'-{i}.25', review_dir=f'candidates/{PAGE_ID.get(s, s)}',
                     identity_id=s),
                **dict(cols, **x)) for i, (s, _, x) in enumerate(sources)])
    table(f'{d}/{band}_source_members.csv', ['source_id', 'band', 'cand_id', 'det_snr'],
          [dict(source_id=s, band=band, cand_id=c, det_snr=v) for s, m, _ in sources for c, v in m])


def make_run(U, main=MAIN, fork=True):
    """A deep run as the catalog pass leaves the work directory: tiers, union, tier queues, raw pages inputs; with the fork's
    products of the served version (``fork``)."""
    union, tiers = {}, {}
    for st, t, band, sid, mem, mult in main:
        tiers.setdefault((f'{U}/source_catalogs_{st}_{t}', band), []).append((sid, mem, {'multiple': mult}))
        union.setdefault(band, []).append((sid, mem, {'multiple': mult, 'stokes': st}))
    for (d, band), src in tiers.items():
        add_catalog(d, band, src)
    for band, src in union.items():
        add_catalog(f'{U}/source_catalogs', band, src)
    for st in ('V', 'I'):
        for t in ('wb', 'sb'):
            src = [(PAGE_ID[s], len(mem), mult) for x, y, _, s, mem, mult in main if (x, y) == (st, t)]
            table(f'{U}/source_catalogs/pages_input_{st}_{t}.csv', ['_sid', 'lst', 'date', 'band', 'n_det', 'label'],
                  [dict(zip(('_sid', 'lst', 'date', 'band'), i.rsplit('_', 3)), n_det=n, label='') for i, n, _ in src])
            write(f'{U}/judgements/queue_p3s3_{st}_{t}.txt', ''.join(f'{i}\n' for i, _, _ in src))
            queues.section_tier_queue(U, f'{st}_{t}', 'deep')
    for m in main:
        write(f'{U}/candidates/{PAGE_ID[m[3]]}/page.png', 'x')
    for name in SR.ROW_FILES:
        write(f'{U}/{name}', 'cand_id\n' + ''.join(f'{c}\n' for m in main for c, _ in m[4]))
    if fork:
        got = {}
        for d, band, sid, mem in FORK:
            got.setdefault((f'{U}/{d}', band), []).append((sid, mem, {}))
        for (d, band), src in got.items():
            add_catalog(d, band, src)
        write(f'{U}/judgements/queue_p3s3_V_fwb_raw.txt', 'x\n')
        write(f'{U}/source_catalogs/pages_input_V_fwb.csv', 'x\n')
        write(f'{U}/source_catalogs/Red_pages_index_V_fwb.csv', 'source_id,review_dir\n')
        write(f'{U}/judgements/queue_p3s3_V_multi.txt', '# queue_name: p3s3_V_multiples\nJ0001+0001_05h_2025-01-01_Red\n'
              'J0003+0004_05h_2025-01-01_23MHz\n')
        write(f'{U}/judgements/queue_p3s3_I_multi.txt', '# queue_name: p3s3_I_multiples\nJ0050+0050_05h_2025-01-01_Green\n'
              'J0060+0060_05h_2025-01-01_Green\n')
    return U


def stokes_queue(U, st):
    """The Stokes queue as the launcher's builder writes it: its tiers' sections joined. Returns the ids in order."""
    sec = {'multi': [], 'single': []}
    for t in ('wb', 'sb'):
        for l in open(f'{U}/judgements/queue_p3s3_{st}_{t}.txt').read().split('\n'):
            if l.startswith('# selection:'):
                cur = 'multi' if 'MULTI-EPOCH' in l.upper() or 'MULTI-INTEGRATION' in l.upper() else 'single'
            elif l.startswith('J'):
                sec[cur].append(l)
    H = CFG.serve.QUEUE_HEADERS['deep_tier']
    write(f'{U}/judgements/queue_p3s3_{st}.txt', '\n'.join([f'# queue_name: p3s3_{st}_deep', H[1]] + sec['multi'] + [H[2]]
                                                         + sec['single']) + '\n')
    return sec['multi'] + sec['single']


def main_view(U):
    """The main catalogs and Stokes queues as the views stage writes them. Returns {Stokes: (files, ids)}."""
    out = {}
    for st in ('V', 'I'):
        files = views.deep_stokes_view(U, st)['files']
        out[st] = (files, stokes_queue(U, st))
    return out


def content_tests(path):
    """{name: ok} of the served_queue content tests read on the chain."""
    return {t: getattr(content, t)(path)[0] for t in ('nonempty', 'protocol', 'sections', 'fork_equal', 'chain_equal')}


def test_chain():
    U = make_run(f'{TMP}/chain/Run_P3SX', fork=False)
    v = main_view(U)
    q, ids = retired.chain_queue(U, 'V', *v['V'], write=False)
    check('write=False names the chain and writes nothing', ids == [PAGE_ID['J0001+0001'], PAGE_ID['J0003+0003']]
          and not os.path.exists(q), (q, ids))
    v['V'][1].reverse()
    q, ids = retired.chain_queue(U, 'V', *v['V'])
    text = open(q).read().split('\n')
    check('the chain: every flagged multiple of the queue, in queue order, under its two header lines',
          ids == [PAGE_ID['J0003+0003'], PAGE_ID['J0001+0001']] and text == ['# queue_name: p3s3_V_multiples',
                                                                         CFG.serve.QUEUE_HEADERS['deep_chain']] + ids + ['']
          and q == f'{U}/judgements/queue_p3s3_V_multi.txt', text)
    check('the chain passes the content tests of its class', all(content_tests(q).values()), content_tests(q))
    good = open(q).read()
    write(q, good.replace(PAGE_ID['J0003+0003'] + '\n', ''))
    ok, _, why = content.chain_equal(q)
    check('chain_equal fails on a chain short of a multiple', not ok and 'missing 1' in why, why)
    write(q, good + PAGE_ID['J0002+0002'] + '\n')
    ok, _, why = content.chain_equal(q)
    check('chain_equal fails on a chain naming a source that is no multiple', not ok and 'only in the chain 1' in why, why)
    write(q, good)
    write(f'{U}/judgements/queue_p3s3_V.txt', f'# queue_name: p3s3_V_deep\n{PAGE_ID["J0003+0003"]}\n')
    ok, _, why = content.chain_equal(q)
    check('chain_equal fails when a multiple of the catalog has no id in the page queue', not ok
          and 'multiples without an id 0' in why and 'only in the chain 1' in why, why)
    write(q, good.replace(PAGE_ID['J0001+0001'] + '\n', ''))
    ok, _, why = content.chain_equal(q)
    check('... and when the chain leaves it out too', not ok and 'multiples without an id 1' in why, why)
    files = {k: [dict(r) for r in rows] for k, rows in v['V'][0].items()}
    why = refusal(retired.chain_queue, U, 'V', files, [PAGE_ID['J0001+0001']], write=False)
    check('a multiple of the catalog in no queue entry refuses, named', 'J0003+0003 (23MHz)' in why and 'not be the full list'
          in why, why)
    for rows in files.values():
        for r in rows:
            r.pop('multiple', None)
    why = refusal(retired.chain_queue, U, 'V', files, v['V'][1], write=False)
    check('a catalog without the grouping\'s flag refuses', 'no column multiple' in why, why)
    U2 = make_run(f'{TMP}/chain0/Run_P3SX', main=[m[:5] + ('0',) for m in MAIN], fork=False)
    v = main_view(U2)
    q, ids = retired.chain_queue(U2, 'V', *v['V'])
    check('no multiple on the page: an empty chain, which its content tests pass', ids == [] and os.path.isfile(q)
          and all(content_tests(q).values()), (ids, content_tests(q)))
    write(q, '# queue_name: p3s3_V_multiples\n')
    check('an empty queue without the chain\'s header still fails nonempty (G1)', not content.nonempty(q)[0])


# ------------------------------------------------------------------------------------------------------------------------
# 3. the version
# ------------------------------------------------------------------------------------------------------------------------
FORK_LEFT = ['judgements/queue_p3s3_V_fwb_raw.txt', 'source_catalogs/Red_pages_index_V_fwb.csv',
             'source_catalogs/pages_input_V_fwb.csv', 'source_catalogs_V_fwb', 'views/source_catalogs_I_multi',
             'views/source_catalogs_V_multi']


def stage(U, name, keys=('V', 'I'), marker=False):
    """views_stage on the run ``U`` with the scripts and the merge check stubbed. Returns (unit, state)."""
    pages = [types.SimpleNamespace(kind='single', stokes=k, key=k, family='review') for k in keys]
    p = types.SimpleNamespace(U=U, U_src=U, parity=False, label='T', log_path=f'{TMP}/{name}.log', run_name='Run_P3SX',
                              pages=pages, retired=[types.SimpleNamespace(key=k) for k in ('V-multi', 'I-multi')])

    def script(what, args, **k):
        if what == 'stokes_queue':
            stokes_queue(*args)
        return types.SimpleNamespace(ok=True, tail=[], reason=None)
    from exopipe.phase3.lib.serve import scripts
    state = flow.new_state()
    with patched((flow, 'excl_note', lambda u, tier=None: None), (views, 'deep_merge_current', lambda U: (True, 'current')),
                 (register, 'set_hold', lambda U, text: ('hold', True)), (scripts, 'run', script)):
        u = deep.views_stage(Run('serve', ['test'], f'{TMP}/rec_{name}', CFG, config_sections=None), p, state, marker=marker)
    return u, state


def test_version():
    U = make_run(f'{TMP}/version/snapshot/Run_P3SX')
    ok, why = retired.leftovers(U)
    check('the clone of the work directory holds the fork\'s products', not ok and
          sorted(os.path.relpath(p, U) for p in retired.fork_files(U)) == FORK_LEFT and why.startswith('6 products'), why)
    u, state = stage(U, 'version')
    left = {ST: open(f'{U}/judgements/queue_p3s3_{ST}_multi.txt').read().split() for ST in ('V', 'I')}
    check('the views stage leaves nothing of the fork in the version', u.status != 'refused' and retired.leftovers(U)[0]
          and not [p for p in FORK_LEFT if os.path.lexists(f'{U}/{p}')], (u.status, u.reason, retired.fork_files(U)))
    check('... and each main page the chain of the one rule in the place of the fork\'s queue',
          PAGE_ID['J0001+0001'] in left['V'] and PAGE_ID['J0003+0003'] in left['V'] and PAGE_ID['J0004+0004'] in left['I']
          and not [x for x in left['V'] + left['I'] if x.startswith(('J0003+0004', 'J005', 'J006'))], left)
    check('... the chain content-tested as an output of the unit', sorted(o['path'] for o in u.outputs if '_multi.' in o['path'])
          == [f'{U}/judgements/queue_p3s3_{s}_multi.txt' for s in ('I', 'V')], u.outputs)
    check('... the retired pages\' source positions read first, for their old links', state['retired_sources'] == {
        'V-multi': {'J0001+0001': [10.5, 0.0 - 0.25], 'J0003+0004': [10.5, -0.25]},
        'I-multi': {'J0050+0050': [10.5, -0.25], 'J0060+0060': [11.5, -1.25]}}, state['retired_sources'])
    check('... main catalogs, tiers and pages inputs untouched', os.path.isfile(f'{U}/source_catalogs_V/Red_sources_survivors.csv')
          and os.path.isdir(f'{U}/source_catalogs_V_wb') and os.path.isdir(f'{U}/source_catalogs'))
    # one main page left out
    U = make_run(f'{TMP}/one/snapshot/Run_P3SX')
    u, _ = stage(U, 'one', keys=('V',))
    check('a publish of one main page while the other still has the fork\'s chain refuses before the fork is removed',
          u.status == 'refused' and 'main page of Stokes I' in (u.reason or '') and not retired.leftovers(U)[0], u.reason)
    def dry(keys, stages=('views', 'start')):
        pg = [types.SimpleNamespace(kind='single', stokes=k, key=k, family='review', port=q)
              for k, q in (('V', 8766), ('I', 8768))]
        p = types.SimpleNamespace(U=U, U_src=U, parity=False, label='T', all_pages=pg, pages=[x for x in pg if x.key in keys],
                                  retired=[types.SimpleNamespace(key='V-multi', port=8772)])
        out = io.StringIO()
        from exopipe.phase3.lib.serve import exclusion_gate
        with patched((exclusion_gate, 'scan_server_page', lambda *a, **k: types.SimpleNamespace(hits=[], summary=lambda: '')),
                     (flow, 'page_index_describe', lambda U: '')), redirect_stdout(out):
            deep.describe(p, stages, None)
        return [l for l in out.getvalue().split('\n') if 'multiples pages retired' in l or 'fork\'s chain' in l]
    check('... the dry form says so, and only then', ['WOULD REFUSE' in l for l in dry(['V'])] == [False, True]
          and 'p8772 -> p8766' in dry(['V'])[0] and len(dry(['V', 'I'])) == 1 and len(dry(['V'], ('start',))) == 1, dry(['V']))
    v = main_view(U)
    retired.chain_queue(U, 'I', *v['I'])
    u, _ = stage(U, 'one2', keys=('V',))
    check('... and passes once that chain is the one rule\'s', u.status != 'refused' and retired.leftovers(U)[0], u.reason)
    # in place (a legacy run is never published so; the marker's run is served): nothing removed
    U = make_run(f'{TMP}/inplace/Run_P3SX')
    stage(U, 'inplace', marker=True)
    check('a run rewritten in place keeps the fork\'s files (only a snapshot version drops them)', not retired.leftovers(U)[0])
    # out of the version, or not plain
    U, other = make_run(f'{TMP}/link/snapshot/Run_P3SX'), make_run(f'{TMP}/link/served/Run_P3SX')
    os.rename(f'{U}/views/source_catalogs_V_multi', f'{TMP}/link/moved')
    os.symlink(f'{other}/views/source_catalogs_V_multi', f'{U}/views/source_catalogs_V_multi')
    n = sum(len(f) for _, _, f in os.walk(other))
    why = refusal(retired.retire_fork, U)
    check('a fork directory linked out of the version refuses; the linked files stay', why and n == sum(
        len(f) for _, _, f in os.walk(other)) and not retired.leftovers(U)[0], why)
    U = make_run(f'{TMP}/sub/Run_P3SX')
    write(f'{U}/source_catalogs_V_fwb/below/x.csv', 'x\n')
    before = sorted(os.path.join(d, x) for d, _, f in os.walk(U) for x in f)
    why = refusal(retired.retire_fork, U)
    check('a subdirectory in a fork directory refuses before anything is removed', 'not a plain file' in why
          and before == sorted(os.path.join(d, x) for d, _, f in os.walk(U) for x in f), why)


# ------------------------------------------------------------------------------------------------------------------------
# 4. the served-removals gate
# ------------------------------------------------------------------------------------------------------------------------


def test_gate():
    S = make_run(f'{TMP}/gate/served/Run_P3SX')
    main_view(S)
    W = make_run(f'{TMP}/gate/new/Run_P3SX')
    main_view(W)
    root = f'{TMP}/gate/root'
    os.makedirs(f'{root}/Run_P3SX')

    def gate(new, entries=()):
        with patched((CFG.paths, CFG.serve.RUN_ROOT_KEY['deep'], root)):
            g = SR.gate(S, S, list(entries), 'P3SX', checked={})
            try:
                return g(new)[1], g.lines
            except Refusal as e:
                return f'REFUSED {e}', getattr(g, 'lines', None)
    why, _ = gate(W)
    check('the seal refuses a version that still holds the fork', why.startswith('REFUSED') and 'products of the retired '
          'multiples fork are in the version' in why, why)
    stage(W, 'gate')
    served, new = SR.read_state(S), SR.read_state(W)
    res = SR.assess(served, new, {})
    got = res['retired']
    check('the retired sources by class: on the main page (same id, or holding one of its members), below 7 sigma, other',
          sorted(x['key'] for x in got['main']) == ['V_fwb/Red:J0001+0001', 'V_multi/23MHz:J0003+0004', 'V_multi/Red:J0001+0001']
          and [x['key'] for x in got['below']] == ['I_multi/Green:J0050+0050']
          and [x['key'] for x in got['other']] == ['I_multi/Green:J0060+0060'], got)
    check('... another source id on the main page is named; the member the main catalog does not serve is counted',
          {x['key']: x['words'] for x in got['main']}['V_multi/23MHz:J0003+0004'] == 'as V/23MHz:J0003+0003'
          and (got['main_short'], got['members_short']) == (1, 1), got)
    check('... what is left to approve: the one source with a member at 7.0 sigma, with its queue entry',
          [s['key'] for s in res['sources']] == ['I_multi/Green:J0060+0060']
          and [q['key'] for q in res['queues']] == ['I_multi/Green:J0060+0060'] and res['rows'] == {}, (res['sources'],
                                                                                                         res['queues'], res['rows']))
    why, _ = gate(W)
    check('the gate refuses that loss, named', why.startswith('REFUSED') and 'I_multi/Green:J0060+0060' in why
          and '1 leave with every member below 7 sigma' in why, why)
    ok, lines = gate(W, [('P3SX', 'I_multi/Green:J0060+0060', 'R-TEST')])
    check('... and passes when an approval names it', not ok.startswith('REFUSED') and any(
        '3 of their sources are on the main pages; 1 leave' in x for x in lines), ok)
    # a source of the main page that leaves is a loss as before, whatever it was in the fork
    Z = make_run(f'{TMP}/gate/short/Run_P3SX', main=[m for m in MAIN if m[3] != 'J0003+0003'], fork=False)
    v = main_view(Z)
    for st in ('V', 'I'):
        retired.chain_queue(Z, st, *v[st])
    why, _ = gate(Z, [('P3SX', 'I_multi/Green:J0060+0060', 'R-TEST')])
    check('a main source that leaves refuses, and its fork source with it (a member at 7 sigma is served nowhere)',
          why.startswith('REFUSED') and 'source V/23MHz:J0003+0003 ' in why and 'source V_multi/23MHz:J0003+0004 ' in why, why)
    src = {'members': frozenset(['a', 'b']), 'snr': {'a': 5.0, 'b': None}}
    empty = {'sources': {}}
    check('a member without a measured S/N is not "below"', retired.classify('I_multi', 'Red', 'J1', src, empty, {})[0] == 'other')
    check('a negative Stokes V S/N counts by its size', retired.classify('V_multi', 'Red', 'J1', {'members': frozenset(['a']),
          'snr': {'a': -7.4}}, empty, {})[0] == 'other' and retired.classify('V_multi', 'Red', 'J1', {
              'members': frozenset(['a']), 'snr': {'a': -6.9}}, empty, {})[0] == 'below')
    check('a source without members is not "below"', retired.classify('I_multi', 'Red', 'J1', {'members': frozenset(),
          'snr': {}}, empty, {})[0] == 'other')
    check('the same member in another band is not on the main page', retired.classify('I_multi', 'Red', 'J1', {
        'members': frozenset(['a']), 'snr': {'a': 9.0}}, {'sources': {('I', 'Green', 'J1'): {}}},
        {('I', 'Green', 'a'): ['J1']})[0] == 'other')
    # the dry form reads the work directory as the views stage would leave it
    D = make_run(f'{TMP}/gate/work/Run_P3SX')
    dry = SR.read_state(D, derive=True)
    check('the dry form of a work directory with the fork\'s files: no fork catalog, the chain of the one rule',
          not [k for k in dry['sources'] if k[0] in retired.CATALOGS]
          and sorted(dry['queues']['queue_p3s3_V_multi.txt']) == [('J0001+0001', 'Red'), ('J0003+0003', '23MHz')]
          and sorted(dry['queues']['queue_p3s3_I_multi.txt']) == [('J0004+0004', 'Green')], dry['queues'])
    d2 = SR.assess(served, dry, {})
    check('... and counts what the seal will', (d2['retired'], [s['key'] for s in d2['sources']], [q['key'] for q in d2['queues']])
          == (res['retired'], [s['key'] for s in res['sources']], [q['key'] for q in res['queues']]), d2['retired'])
    with rule('production'):
        r = SR.assess(served, new, {})
    check("MULTIPLES_RULE 'production': every fork source not served is a loss, none split", 'retired' not in r
          and len([s for s in r['sources'] if s['catalog'] in retired.CATALOGS]) == 5, r['sources'])


# ------------------------------------------------------------------------------------------------------------------------
# 5. the registry, 6. the server
# ------------------------------------------------------------------------------------------------------------------------


def rev(i, title, **kw):
    return dict(dict(id=f'p{i}', kind='review', code='/x/ops/classify_transients.py',
                     argv=['--run', '/data99/r/Run_P3SX', '--queue', 'q.txt', '--title', title], env={}, legacy_port=i,
                     greenlit=False, inspection_legacy_port=None, inspection_title=None, title=title), **kw)


GONE = [dict(id='p8772', successor='p8766', legacy_ports=[8772, 8793], text='The deep Stokes V multiples page was retired.',
             was='Run_P3SX', sources={'J0001+0001': [10.5, -0.25]}),
        dict(id='p8773', successor='p8768', legacy_ports=[8773, 8794], text='gone', was='Run_P3SX', sources={})]


def registry(name):
    d = f'{TMP}/{name}'
    site = f'{TMP}/{name}_site'
    write(f'{site}/index.html', '<html><body><a href="http://localhost:8772/">multiples</a>'
                                '<a href="http://localhost:8766/">V</a></body></html>')
    hub = dict(id='hub', kind='static', root=site, greenlit=False)
    pages = [rev(8766, 'V'), rev(8768, 'I'), rev(8772, 'V multiples', inspection_legacy_port=8793),
             rev(8773, 'I multiples', inspection_legacy_port=8794)]
    for f, x in (('registry.json', [hub] + pages), ('registered_pages.json', pages[1:]), ('pinned_pages.json', [hub] + pages)):
        write(f'{d}/{f}', json.dumps({'pages': x}, indent=1))
    write(f'{d}/greenlit_pages.json', json.dumps({'pages': {'p8766': {'since': 't'}, 'p8772': {'since': 't'}}}))
    return d


def ids_of(d):
    return {f: [e['id'] for e in json.load(open(f'{d}/{f}'))['pages']] for f in
            ('registry.json', 'registered_pages.json', 'pinned_pages.json')}


def test_registry():
    d = registry('reg')
    new = [rev(8766, 'V new'), rev(8768, 'I new')]
    raw = {f: open(f'{d}/{f}').read() for f in os.listdir(d)}
    why = refusal(register.prepare, new, d, retire=[dict(GONE[0], successor='p9999')])
    check('a successor that is not registered refuses', 'p9999, which is not registered' in why, why)
    why = refusal(register.prepare, new + [rev(8772, 'x')], d, retire=GONE)
    check('a page both registered and retired refuses', 'p8772 is both registered and retired' in why, why)
    prep = register.prepare(new, d, retire=GONE)
    check('prepare writes nothing', {f: open(f'{d}/{f}').read() for f in os.listdir(d)} == raw)
    res = register.write(prep)
    left = ids_of(d)
    check('one registration takes the retired pages out of the registry, the registered and the pinned entries',
          left == {'registry.json': ['hub', 'p8766', 'p8768'], 'registered_pages.json': ['p8766', 'p8768'],
                   'pinned_pages.json': ['hub', 'p8766', 'p8768']}, left)
    check('... their former entries in the record', [(e['id'], e['title']) for e in res['retired']]
          == [('p8772', 'V multiples'), ('p8773', 'I multiples')], res['retired'])
    check('... Gregg\'s greenlit list as it was', open(f'{d}/greenlit_pages.json').read() == raw['greenlit_pages.json'])
    got = json.load(open(f'{d}/{TP.RETIRED_FILE}'))['pages']
    check('... and the retired file for the server', sorted(got) == ['p8772', 'p8773'] and got['p8772']['successor'] == 'p8766'
          and got['p8772']['sources'] == {'J0001+0001': [10.5, -0.25]} and got['p8772']['since'], got)
    t = open(f'{d}/{TP.RETIRED_FILE}').read()
    register.write(register.prepare(new, d, retire=[dict(GONE[0], sources={}), GONE[1]]))
    check('a later publish retires them again and keeps the first record (its sources)', open(
        f'{d}/{TP.RETIRED_FILE}').read() == t)
    register.write(register.prepare(new, d))
    check('a registration that retires nothing leaves the file', open(f'{d}/{TP.RETIRED_FILE}').read() == t)
    register.register([res['retired'][0]], d)
    left = ids_of(d)
    check('the rollback: the former entry registered again is served, and no longer retired', 'p8772' in left['registry.json']
          and sorted(json.load(open(f'{d}/{TP.RETIRED_FILE}'))['pages']) == ['p8773'], left)
    e2 = f'{TMP}/reg2'
    os.makedirs(e2)
    write(f'{e2}/registry.json', json.dumps({'pages': [rev(8766, 'V')]}))
    register.register([rev(8766, 'V2')], e2)
    check('a registry without retired pages gets neither a retired nor a pinned file', sorted(os.listdir(e2))
          == ['.registry.lock', 'registered_pages.json', 'registry.json'], os.listdir(e2))
    # the plan's pages as retire= takes them, through flow.register_pages
    pages = [types.SimpleNamespace(key=k, port=p, twin=t, stokes=k[0]) for k, p, t in (('V', 8766, 8796), ('I', 8768, 8797))]
    gone = [types.SimpleNamespace(key=k, port=p, twin=t, stokes=k[0]) for k, p, t in (('V-multi', 8772, 8793),
                                                                                      ('I-multi', 8773, 8794))]
    plan = types.SimpleNamespace(run_name='Run_P3SX', all_pages=pages, retired=gone)
    r = retired.registry_pages(plan, gone, {'V-multi': {'J1': [1.0, 2.0]}})
    check('the retirement\'s entries: id, successor, both old ports, the run and the sources', [
        (x['id'], x['successor'], x['legacy_ports'], x['was'], x['sources']) for x in r] == [
            ('p8772', 'p8766', [8772, 8793], 'Run_P3SX', {'J1': [1.0, 2.0]}), ('p8773', 'p8768', [8773, 8794], 'Run_P3SX', {})]
          and '"multiples chain"' in r[0]['text'], r)


def test_register_pages():
    """flow.register_pages hands the plan's retired pages to the ONE registration, and notes them."""
    seen = {}

    class Stop(Exception):
        pass

    def prepare(entries, d, **kw):
        seen.update(entries=entries, kw=kw)
        raise Refusal('stop here')
    import contextlib
    pg = types.SimpleNamespace(key='V', port=8766, twin=8796, stokes='V', unit='V')
    other = types.SimpleNamespace(key='I', port=8768, twin=8797, stokes='I')
    gone = types.SimpleNamespace(key='V-multi', port=8772, twin=8793, stokes='V')
    for label, retire in (('retired', [gone]), ('none', [])):
        plan = types.SimpleNamespace(run_name='Run_P3SX', all_pages=[pg, other], retired=retire, tier='deep', pages=[pg],
                                     family='review',
                                     log_path=f'{TMP}/rp.log', parity=False, U=f'{TMP}/rp')
        with patched((register, 'prepare', prepare), (register, 'listeners', lambda plan: (1, 2)),
                     (register, 'registry_dir', lambda plan: f'{TMP}/rpd'), (register, 'check_server', lambda ports, d: {}),
                     (register, 'registry_lock', lambda d: contextlib.nullcontext())):
            flow.register_pages(Run('serve', ['test'], f'{TMP}/rec_rp_{label}', CFG, config_sections=None), plan,
                                lambda u: ([(pg, f'{TMP}/rp', {'id': 'p8766'}, None, [])], {}), 'reg_' + label, inc_log=False,
                                retired_sources={'V-multi': {'J1': [1.0, 2.0]}})
        seen[label] = dict(seen.get('kw') or {})
        seen['kw'] = None
    check('the retired pages reach the registration with their sources; a plan without any passes none',
          [(x['id'], x['successor'], x['sources']) for x in seen['retired'].get('retire', [])]
          == [('p8772', 'p8766', {'J1': [1.0, 2.0]})] and seen['none'] == {}, seen)


def test_server():
    d = registry('srv')
    register.write(register.prepare([rev(8766, 'V'), rev(8768, 'I')], d, retire=GONE))
    st = TP.Store(f'{d}/registry.json', builds=False)

    def get(path, inspect=False, method='GET'):
        s, h, b = TP.serve_request(st, inspect, method, path, {}, b'conf=REAL' if method == 'POST' else b'')
        return s, b.decode('utf-8', 'replace')
    s, b = get('/p/p8772/')
    check('an old link of a retired page: 410 with the page that holds its sources', s == 410 and 'href="/p/p8766/"' in b
          and 'The deep Stokes V multiples page was retired.' in b, (s, b))
    s, b = get('/p/p8772/source/J0001+0001')
    check('... a source: linked on that page with its position, from which the page lists the nearest sources', s == 410 and
          'href="/p/p8766/source/J0001%2B0001?ra=10.5&amp;dec=-0.25&amp;was=Run_P3SX"' in b, (s, b))
    s, b = get('/p/p8772/source/%3Cscript%3E')
    check('... an unknown name: linked without a position, escaped', s == 410 and '<script>' not in b
          and 'href="/p/p8766/source/%3Cscript%3E"' in b, b)
    s, b = get('/p/p8772/source/J0001+0001', method='POST')
    check('a label posted to a retired page is recorded nowhere, and says so', s == 410 and 'Nothing was recorded' in b, (s, b))
    s, b = get('/p/p8772/', inspect=True)
    s2, _ = get('/p/p8773/', inspect=True)
    check('the inspection listener: the notice only where the successor is greenlit', s == 410 and s2 == 404, (s, s2))
    s, b = get('/')
    check('a hub link by the old port leads to the notice, the others to their page', '/p/p8772/' in b and '/p/p8766/' in b
          and ':8772' not in b, b)
    check('... the port map: every port of a retired page', {k: v for k, v in st.port_map().items() if v == 'p8772'}
          == {8772: 'p8772', 8793: 'p8772'} or {str(k): v for k, v in st.port_map().items() if v == 'p8772'}
          == {'8772': 'p8772', '8793': 'p8772'}, st.port_map())
    s, _ = get('/p/p9999/')
    check('a page that never was: 404', s == 404, s)
    write(f'{d}/{TP.RETIRED_FILE}', '{"pages": [')
    with redirect_stdout(io.StringIO()):
        err, sys.stderr = sys.stderr, io.StringIO()
        try:
            s, b = get('/p/p8772/')
        finally:
            sys.stderr = err
    check('a retired file that cannot be read keeps what was read before', s == 410, (s, b[:200]))
    st0 = TP.Store(f'{registry("srv0")}/registry.json', builds=False)
    check('a registry without a retired file: nothing retired', st0.retired_pages() == {}
          and TP.retired_reply(st0, False, 'GET', 'p8772', '/') is None)
    # an id registered again is served, whatever the file says
    reg = json.load(open(f'{d}/registry.json'))
    reg['pages'].append(rev(8772, 'V multiples', inspection_legacy_port=8793))
    st1 = TP.Store(write(f'{TMP}/srv1/registry.json', json.dumps(reg)), builds=False)
    write(f'{TMP}/srv1/{TP.RETIRED_FILE}', json.dumps({'pages': {'p8772': dict(GONE[0]), 'p8773': dict(GONE[1])}}))
    check('a registered page\'s ports are its own', len([1 for v in st1.port_map().values() if v == 'p8772']) == 2
          and st1.entry('p8772') is not None, st1.port_map())


TESTS = (test_plan, test_chain, test_version, test_gate, test_registry, test_register_pages, test_server)


def main():
    for t in TESTS:
        print(f'== {t.__name__}', flush=True)
        t()
    print(f'{N[0] - len(FAILED)} of {N[0]} checks passed' + ('' if not FAILED else ': FAILED ' + '; '.join(FAILED)))
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
