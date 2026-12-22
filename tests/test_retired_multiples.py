#!/usr/bin/env python3
"""Tests of the retirement of the deep multiples pages under the one multiples rule (lib/serve/retired.py; Gregg 2026-10-27):
data-free, plain checks, runnable with python, under a minute. Each run works in a new temp directory and leaves it there.

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_retired_multiples.py

1. the plan: a deep publish has the two main pages, each with the multiples chain and no second catalog; a parity serve and
   MULTIPLES_RULE 'production' keep the four pages; a retired page named by --pages refuses;
2. the chain: every flagged multiple of the page's queue, in queue order, written with the header its content tests know; a
   catalog without the flag, or a multiple in no queue entry, refuses; the content test compares it with the grouping's own
   table and fails with a sentence on a chain short, in excess, in another order or without its header, and on a table or
   catalog it cannot read the flag of;
3. the version: the views stage removes every product of the fork from the snapshot, only from it, and refuses a link out of
   it, a subdirectory, and a publish that leaves the other main page on the fork's chain; the seal refuses a leftover;
4. the served-removals gate: each lost source is judged once; one whose detections the main page shows stays (named, with every
   detection it loses; one at 7 sigma or more, or without an S/N, refuses); one below 7 sigma leaves by the ruling; any other
   refuses until an approval names it. Later publishes: the chain is the main catalog's own;
5. the registry: one change registers the main pages and takes the retired ones out of the registry, the registered and the
   pinned entries; the retired file keeps the entries that were served, through a stop after any one of the writes; it alone
   stops a retirement when it cannot be read; a page is retired only with its own main page;
6. the two-port server: an old link (by path or by port) gets a page naming the successor and, for a source, where its
   detections were on the main page on the day of the record; a label posted to it is recorded nowhere;
7. one deep publish of a scratch run end to end (convert, refused, approved, the way back by restore-pages, the next publish):
   the old links' positions, the hub rows of the retired pages, both printed steps of the way back.
"""
import argparse
import copy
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
RULINGS = {'R-TEST': None}      # catalog_conform.APPROVALS_REASON_CHECKED of the tests' approvals: whatever made the loss

from exopipe.phase3.config import CFG                                               # noqa: E402
from exopipe.phase3.core.record import Refusal, Run                                  # noqa: E402
from exopipe.phase3.lib.serve import deep, flow, plan as planmod, queues, register, retired, tests as content  # noqa: E402
from exopipe.phase3.lib.serve import two_port as TP, versions, views                 # noqa: E402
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
    check('--pages V-multi refuses, naming the main page and not saying that it holds every source', 'retired under the one '
          'multiples rule' in why and '- page V holds the multiples chain of that rule, which is not every source' in why, why)
    with rule('production'):
        q = make()
    check("MULTIPLES_RULE 'production': the four pages, nothing retired, the chain's second catalog",
          [pg.key for pg in q.pages] == ['V', 'I', 'V-multi', 'I-multi'] and q.retired == []
          and '--mchain-catalog-dir' in q.argv(q.pages[0], 'UTC'), [pg.key for pg in q.pages])
    r = planmod.make(ns(port_offset=20000), f'{TMP}/parity')
    for kw in ({'restart': True}, {'stop': True}):
        q = make(**kw)
        check(f'a plan to {list(kw)[0]} page servers retires nothing: it handles the pages as they are registered', q.retired == []
              and [pg.key for pg in q.all_pages if pg.family == 'review'] == ['V', 'I', 'V-multi', 'I-multi']
              and all('mchain_catalog' in pg.c for pg in q.all_pages if pg.key in ('V', 'I')), [pg.key for pg in q.all_pages])
    check('a parity serve keeps the four pages (it reproduces production\'s)', r.parity and r.retired == []
          and [pg.key for pg in r.pages] == ['V', 'I', 'V-multi', 'I-multi']
          and '--mchain-catalog-dir' in r.argv(r.pages[0], 'UTC'), [pg.key for pg in r.pages])
    check('the plan of another tier retires nothing', make(tier='sublst', run_label=None, lsts='05h').retired == [])
    check('the class entry of the page table is unchanged by a plan (its mchain_catalog stays for a parity serve)',
          'mchain_catalog' in CFG.serve.PAGES[('deep', 'V')] and 'mchain_catalog' in CFG.serve.PAGES[('deep', 'I')])
    d = f'{TMP}/plan_registry'
    for left, want in (([], ('1-hour-multiples',)), ([8773], ()), ([8772, 8773], ())):
        write(f'{d}/registry.json', json.dumps({'pages': [rev(i, 'x') for i in [8766] + left]}))
        with patched((register, 'registry_dir', lambda plan: d)):
            got = deep._hub_remove(p), deep._hub_remove(r)
        check(f'the hub rows that leave with {len(left)} retired pages still registered: '
              + ('the multiples tier only' if want else 'none (a tier\'s rows are those of both pages)'), got == (want, ()), got)


# ------------------------------------------------------------------------------------------------------------------------
# 2. a small deep run and its chain
# ------------------------------------------------------------------------------------------------------------------------
# main sources: (Stokes, tier, band, source id, members [(cand_id, S/N)], multiple, the served identity)
MAIN = [('V', 'wb', 'Red', 'J0001+0001', [('VD_1', 9.0), ('VD_2', -8.0)], '1'),
        ('V', 'sb', '23MHz', 'J0002+0002', [('VD_3', 7.5)], '0'),
        ('V', 'sb', '23MHz', 'J0003+0003', [('VD_4', 7.1), ('VD_5', 7.2)], '1'),
        ('I', 'wb', 'Green', 'J0004+0004', [('ID_6', 12.0), ('ID_7', 8.0)], '1'),
        ('I', 'sb', '27MHz', 'J0005+0005', [('ID_8', 7.4)], '0')]
# the served fork: (catalog directory, band, source id, members); the first two rows are one source, in two of its catalogs
FORK = [('views/source_catalogs_V_multi', 'Red', 'J0001+0001', [('VD_1', 9.0), ('VD_2', -8.0)]),        # same id
        ('source_catalogs_V_fwb', 'Red', 'J0001+0001', [('VD_1', 9.0), ('VD_2', -8.0)]),
        ('views/source_catalogs_V_multi', '23MHz', 'J0003+0004', [('VD_4', 7.1), ('VF_1', 7.7), ('VF_2', -7.0),   # renamed: only
                                                                  ('VF_3', -6.9), ('VF_4', '')]),       # VD_4 is on the page
        ('views/source_catalogs_I_multi', 'Green', 'J0050+0050', [('IF_1', 5.5), ('IF_2', 6.9)]),        # below 7 sigma
        ('views/source_catalogs_I_multi', 'Green', 'J0060+0060', [('IF_3', 5.5), ('IF_4', 7.0)]),        # one at 7: other
        ('views/source_catalogs_I_multi', '27MHz', 'J0005+0005', [('ID_8', 7.4), ('IF_5', 6.0)])]        # stays, no multiple
PAGE_ID = {'J0001+0001': 'J0001+0001_05h_2025-01-01_Red', 'J0002+0002': 'J0002+0002_05h_2025-01-01_23MHz',
           'J0003+0003': 'J0003+0003_05h_2025-01-01_23MHz', 'J0004+0004': 'J0004+0004_05h_2025-01-01_Green',
           'J0005+0005': 'J0005+0005_05h_2025-01-01_27MHz', 'J0003+0009': 'J0003+0009_05h_2025-01-01_23MHz'}
IDENTITY = {'J0003+0009': 'J0003+0003'}         # source id -> identity_id, where they differ (a renamed source)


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
                     identity_id=IDENTITY.get(s, s)),
                **dict(cols, **x)) for i, (s, _, x) in enumerate(sources)])
    table(f'{d}/{band}_source_members.csv', ['source_id', 'band', 'cand_id', 'det_snr'],
          [dict(source_id=s, band=band, cand_id=c, det_snr=v) for s, m, _ in sources for c, v in m])


def grouping(U, st, sources):
    """The grouping's own table of Stokes ``st`` (lib/catalog/grouping_stage): a row per detection, the flag on each."""
    table(f'{U}/grouping_{st}/detections.csv', ['cand_id', 'stokes', 'band', 'identity_name', 'multiple'],
          [dict(cand_id=c, stokes=st, band=band, identity_name=sid, multiple=mult) for x, _, band, sid, mem, mult in sources
           if x == st for c, _ in mem])


def make_run(U, main=MAIN, fork=True):
    """A deep run as the catalog pass leaves the work directory: grouping tables, tiers, union, tier queues, raw pages inputs;
    with the fork's products of the served version (``fork``)."""
    for st in ('V', 'I'):
        grouping(U, st, main)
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
              'J0060+0060_05h_2025-01-01_Green\nJ0005+0005_05h_2025-01-01_27MHz\n'
              'J0070+0070_05h_2025-01-01_Green\n')               # an entry whose source is in no catalog: served nowhere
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
    v['V'][1].reverse()                              # the page's own queue order again
    q, ids = retired.chain_queue(U, 'V', *v['V'])
    check('the chain passes the content tests of its class', all(content_tests(q).values()), content_tests(q))
    # the content test compares the chain with the grouping's own table, not with the catalog the chain was written from
    good, qpage, tab = open(q).read(), f'{U}/judgements/queue_p3s3_V.txt', f'{U}/grouping_V/detections.csv'
    page = open(qpage).read()
    with open(tab, newline='') as f:
        rows = f.read()
    a, b, c = (PAGE_ID[x] + '\n' for x in ('J0001+0001', 'J0003+0003', 'J0002+0002'))
    flag = lambda v: rows.replace(',1\r\n', f',{v}\r\n')
    header = CFG.serve.QUEUE_HEADERS['deep_chain'] + '\n'
    cases = [('a chain short of a multiple', {q: good.replace(b, '')}, 'missing 1'),
             ('a chain naming a source that is no multiple', {q: good + c}, 'only in the chain 1'),
             ('the same ids in another order', {q: good.replace(a + b, b + a) if a + b in good else good.replace(b + a, a + b)}, 'in another order or twice'),
             ('an id twice', {q: good + a}, 'in another order or twice'),
             ('an empty chain beside a table with multiples', {q: good.replace(a, '').replace(b, '')}, 'missing 2'),
             ('a chain without its header line', {q: good.replace(header, '')}, 'without its header line'),
             ('a multiple of the table without an id in the page queue (the chain leaves it out too)',
              {q: good.replace(a, ''), qpage: page.replace(a, '')}, "the page's queue does not name 1"),
             ('... or still names it', {qpage: page.replace(a, '')}, 'only in the chain 1'),
             ('an id of the page queue that the table does not hold', {qpage: page + 'J0099+0099_05h_2025-01-01_Red\n'},
              "1 ids of the page's queue are not in grouping_V/detections.csv"),
             ('no grouping table', {tab: None}, 'no grouping table grouping_V/detections.csv'),
             ('an empty table', {tab: rows.split('\n')[0] + '\n'}, 'grouping_V/detections.csv is empty'),
             ('a table without the column', {tab: rows.replace('multiple', 'multi')}, 'has no column multiple'),
             ('blank flags', {tab: flag('')}, "holds the flag multiple ''"),
             ('a flag "yes"', {tab: flag('yes')}, "holds the flag multiple 'yes'"),
             ('a flag 3 (a count, not the flag)', {tab: flag('3')}, "holds the flag multiple '3'"),
             ('a source both multiple and not', {tab: rows.replace(',1\r\n', ',0\r\n', 1)}, 'calls 1 sources both multiple and not'),
             ('every flag 0 while the chain names two', {tab: flag('0')}, 'only in the chain 2'),
             ('a row without a source name', {tab: rows.replace('J0002+0002', '')}, 'without an identity_name or a band')]
    for what, change, want in cases:
        was = {q: good, qpage: page, tab: rows}
        for p, text in change.items():
            if text is None:
                os.remove(p)
            else:
                with open(p, 'w', newline='') as f:
                    f.write(text)
        try:
            ok, _, why = content.chain_equal(q)
        except Exception as e:                      # noqa: BLE001 - a content test answers, it does not raise
            ok, why = True, f'raised {type(e).__name__}: {e}'
        check(f'chain_equal fails with a sentence on {what}', not ok and want in why, why)
        for p, text in was.items():
            with open(p, 'w', newline='') as f:
                f.write(text)
    check('... and passes again on the files as they were', content.chain_equal(q)[0], content.chain_equal(q))
    with open(tab, 'w', newline='') as f:
        f.write(flag(' 1.0 '))
    check('the flag is read as the chain\'s writer reads it (retired.is_multiple): " 1.0 " is a multiple',
          content.chain_equal(q)[0] and retired.is_multiple({'multiple': ' 1.0 '}, 'x'), content.chain_equal(q))
    with open(tab, 'w', newline='') as f:
        f.write(rows)
    files = {k: [dict(r) for r in rows] for k, rows in v['V'][0].items()}
    why = refusal(retired.chain_queue, U, 'V', files, [PAGE_ID['J0001+0001']], write=False)
    check('a multiple of the catalog in no queue entry refuses, named', 'J0003+0003 (23MHz)' in why and 'not be the full list'
          in why, why)
    for rows in files.values():
        for r in rows:
            r.pop('multiple', None)
    why = refusal(retired.chain_queue, U, 'V', files, v['V'][1], write=False)
    check('a catalog without the grouping\'s flag refuses', 'no column multiple' in why, why)
    for rows in files.values():
        for r in rows:
            r['multiple'] = ''
    why = refusal(retired.chain_queue, U, 'V', files, v['V'][1], write=False)
    check('... and one whose flag is blank (not "no multiple")', "the flag multiple '', neither 1 nor 0" in why, why)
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
    before, pos = SR.read_state(U)['sources'], retired.positions(U)
    check('the positions of the retired pages\' sources, read from their catalogs', pos == {
        ('V', 'Red', 'J0001+0001'): [10.5, -0.25], ('V', '23MHz', 'J0003+0004'): [10.5, -0.25],
        ('I', 'Green', 'J0050+0050'): [10.5, -0.25], ('I', 'Green', 'J0060+0060'): [11.5, -1.25],
        ('I', '27MHz', 'J0005+0005'): [10.5, -0.25]}, pos)
    u, state = stage(U, 'version')
    left = {ST: open(f'{U}/judgements/queue_p3s3_{ST}_multi.txt').read().split() for ST in ('V', 'I')}
    check('the views stage leaves nothing of the fork in the version', u.status != 'refused' and retired.leftovers(U)[0]
          and not [p for p in FORK_LEFT if os.path.lexists(f'{U}/{p}')], (u.status, u.reason, retired.fork_files(U)))
    check('... and each main page the chain of the one rule in the place of the fork\'s queue',
          PAGE_ID['J0001+0001'] in left['V'] and PAGE_ID['J0003+0003'] in left['V'] and PAGE_ID['J0004+0004'] in left['I']
          and not [x for x in left['V'] + left['I'] if x.startswith(('J0003+0004', 'J005', 'J006'))], left)
    check('... the chain content-tested as an output of the unit', sorted(o['path'] for o in u.outputs if '_multi.' in o['path'])
          == [f'{U}/judgements/queue_p3s3_{s}_multi.txt' for s in ('I', 'V')], u.outputs)
    check('... main catalogs, tiers and pages inputs untouched', os.path.isfile(f'{U}/source_catalogs_V/Red_sources_survivors.csv')
          and os.path.isdir(f'{U}/source_catalogs_V_wb') and os.path.isdir(f'{U}/source_catalogs'))
    got = retired.placements(before, pos, SR.read_state(U))
    check('... where each source of the retired pages is on the main page now: in the chain sample, outside it, or not there',
          got == {'V-multi': {'J0001+0001': {'ra': 10.5, 'dec': -0.25, 'bands': {'Red': {'chain': ['J0001+0001'], 'page': []}}},
                              'J0003+0004': {'ra': 10.5, 'dec': -0.25, 'bands': {'23MHz': {'chain': ['J0003+0003'], 'page': []}}}},
                  'I-multi': {'J0005+0005': {'ra': 10.5, 'dec': -0.25, 'bands': {'27MHz': {'chain': [], 'page': ['J0005+0005']}}},
                              'J0050+0050': {'ra': 10.5, 'dec': -0.25, 'bands': {'Green': {'chain': [], 'page': []}}},
                              'J0060+0060': {'ra': 11.5, 'dec': -1.25, 'bands': {'Green': {'chain': [], 'page': []}}}}}, got)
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
            g = SR.gate(S, S, list(entries), 'P3SX', checked=RULINGS)
            try:
                return g(new)[1], g.lines
            except Refusal as e:
                return f'REFUSED {e}', getattr(g, 'lines', None)
    why, _ = gate(W)
    check('the seal refuses a version that still holds the fork', why.startswith('REFUSED') and 'products of the retired '
          'multiples fork are in the version' in why, why)
    stage(W, 'gate')
    served, new = SR.read_state(S), SR.read_state(W)
    plain = SR.compare(served, new)
    res = SR.assess(served, new, {})
    got = res['retired']
    check('the retired sources by class, each once although two catalogs hold one of them: on the main page (same name, or its '
          'detections under another), below 7 sigma, other', [(x['key'], x['page'], x['names']) for x in got['main']]
          == [('I_multi/27MHz:J0005+0005', 'p8768', ['J0005+0005']), ('V_multi/23MHz:J0003+0004', 'p8766', ['J0003+0003']),
              ('V_multi/Red:J0001+0001', 'p8766', ['J0001+0001'])]
          and [x['key'] for x in got['below']] == ['I_multi/Green:J0050+0050']
          and [x['key'] for x in got['other']] == ['I_multi/Green:J0060+0060'] and got['n_chain'] == 2
          and res['n_sources'] == plain['n_sources'] - 1 == len(MAIN) + 5, (got, res['n_sources']))
    check('... the detections that leave, each with its S/N, the page\'s name of its source and why; of a source that stays, '
          'those at 7 sigma (exactly) or more, or without an S/N, refused', [
              (x['cand_id'], x['snr'], x['key'], x['names'], x['refused']) for x in got['lost']] == [
              ('IF_5', 6.0, 'I_multi/27MHz:J0005+0005', ['J0005+0005'], False),
              ('IF_1', 5.5, 'I_multi/Green:J0050+0050', [], False), ('IF_2', 6.9, 'I_multi/Green:J0050+0050', [], False),
              ('VF_1', 7.7, 'V_multi/23MHz:J0003+0004', ['J0003+0003'], True),
              ('VF_2', -7.0, 'V_multi/23MHz:J0003+0004', ['J0003+0003'], True),
              ('VF_3', -6.9, 'V_multi/23MHz:J0003+0004', ['J0003+0003'], False),
              ('VF_4', None, 'V_multi/23MHz:J0003+0004', ['J0003+0003'], True)]
          and {x['how'] for x in got['lost']} == {'only the former multiples chain showed it'}, got['lost'])
    check('... and the rows of the served main pages, both samples: V 1 in both, 2 in the main chain only, 1 in the multiples chain '
          'only (its detection is on the page under another identity), all stay; I 1 in both and 1 main stay, 2 multiples leave',
          got['rows'] == {'V': {'both': [1, 0], 'main': [2, 0], 'multiples': [1, 0]},
                          'I': {'both': [1, 0], 'main': [1, 0], 'multiples': [0, 2]}}, got['rows'])
    multi = 'views/source_catalogs_V_multi'
    check('... what is left to approve: those detections as rows, the source with a detection at 7.0 sigma, its queue entry, and '
          'the queue entry whose source is served nowhere', res['rows'] == {c: [multi] for c in ('VF_1', 'VF_2', 'VF_4')}
          and [s['key'] for s in res['sources']] == ['I_multi/Green:J0060+0060'] and sorted(q['key'] for q in res['queues'])
          == ['I_multi/Green:J0060+0060', 'I_multi/Green:J0070+0070'] and got['queues'] == 3,
          (res['sources'], res['queues'], res['rows']))
    why, _ = gate(W)
    text = why.split('\n')
    check('the gate refuses those losses, named', why.startswith('REFUSED') and all(any(l.startswith(x) and 'NOT APPROVED' in l
          for l in text) for x in ('  source I_multi/Green:J0060+0060 ', '  queue queue_p3s3_I_multi.txt: source '
                                   'I_multi/Green:J0060+0060 ', '  queue queue_p3s3_I_multi.txt: source I_multi/Green:J0070+0070 ',
                                   f'  row VF_1 ({multi}) ', f'  row VF_2 ({multi}) ', f'  row VF_4 ({multi}) ')), why)
    want = ('  former multiples chain, renamed: V_multi/23MHz:J0003+0004 is on page p8766 as J0003+0003',
            '  former multiples chain, lost detection: VF_2 (-7.00 sigma, 23MHz) of V_multi/23MHz:J0003+0004, on the page as J0003+0003: '
            'only the former multiples chain showed it; refused unless approved',
            '  former multiples chain, lost detection: VF_3 (-6.90 sigma, 23MHz) of V_multi/23MHz:J0003+0004, on the page as J0003+0003: '
            'only the former multiples chain showed it; below 7 sigma, leaves by the ruling',
            '  former multiples chain, lost detection: VF_4 (no S/N, 23MHz) of V_multi/23MHz:J0003+0004, on the page as J0003+0003: '
            'only the former multiples chain showed it; refused unless approved',
            '  former multiples chain, lost detection: IF_1 (+5.50 sigma, Green) of I_multi/Green:J0050+0050: only the former '
            'multiples chain showed it; below 7 sigma, leaves by the ruling',
            '  former multiples chain, below 7 sigma: I_multi/Green:J0050+0050 leaves (2 detections, highest |S/N| 6.90)',
            '  page p8768, its rows (one per identity over its bands, both samples of the served page): 4; 2 stay (one of their '
            'detections is on the new page) and 2 leave; in both samples: 1 stay, 0 leave, main chain only: 1 stay, 0 leave, '
            'multiples chain only: 0 stay, 2 leave')
    check('... the report names the renamed source, every lost detection and every source that leaves', all(x in text for x in want)
          and sum(l.startswith('  former multiples chain, renamed:') for l in text) == 1
          and sum(l.startswith('  former multiples chain, lost detection:') for l in text) == 7
          and any(l.startswith('  source I_multi/Green:J0060+0060 ') and 'the former multiples chain showed IF_3 +5.50 sigma, IF_4 +7.00 '
                  'sigma (2 detections, highest |S/N| 7.00)' in l for l in text), [x for x in want if x not in text] or why)
    check('... and counts them: 5 sources, 3 stay, 1 renamed, 1 below, 1 other; 5 detections of 2 sources that stay',
          any('5 sources, each counted once' in l and '3 stay on the main pages (2 of them in the multiples chain sample, 1 '
              'outside it; 1 under another name); 1 leave with every detection below 7 sigma' in l and '; 1 leave with one at 7 '
              'sigma or more' in l and l.endswith('; 3 entries of the former multiples queues covered with them') for l in text)
          and any('of the 3 sources that stay, 2 lose 5 detections: 3 refused unless approved' in l and 'and 2 below 7 sigma' in l
                  for l in text) and '3 of the rows are detections of the former multiples chain, lost from no catalog file' in why,
          text[:12])
    need = ['I_multi/Green:J0060+0060', 'I_multi/Green:J0070+0070', 'VF_1', 'VF_2', 'VF_4']
    appr = lambda *keys: [('P3SX', k, 'R-TEST') for k in keys]
    ok, lines = gate(W, appr(*need))
    check('... and passes when an approval names each', not ok.startswith('REFUSED') and not any('NOT APPROVED' in l or 'STALE' in l
          for l in lines), ok)
    for k in need:
        why, _ = gate(W, appr(*[x for x in need if x != k]))
        check(f'... refused again without the approval of {k}', why.startswith('REFUSED') and f'{k} ' in why
              and 'NOT APPROVED' in why, why[:600])
    ok, lines = gate(W, appr('VF_3', 'I_multi/Green:J0050+0050', *need))
    check('an approval of a detection or source that leaves by the ruling is unused, not stale', not ok.startswith('REFUSED') and [
        l for l in lines if 'by the ruling: unused' in l] == [
            f'  note: approval {k} (R-TEST) names something served that leaves with the former multiples chain by the ruling: '
            f'unused' for k in ('I_multi/Green:J0050+0050', 'VF_3')], ok)
    why, _ = gate(W, appr('VF_99', *need))
    check('an approval of a detection that nothing served holds is stale: refused', why.startswith('REFUSED')
          and 'approval VF_99 (R-TEST) STALE OR MISTYPED' in why, why)
    # why a detection left, and a catalog row among them
    def world(edit):
        a, b = copy.deepcopy(served), copy.deepcopy(new)
        edit(a, b)
        return SR.assess(a, b, {})
    R = SR.ROW_FILES

    def causes(a, b):
        b['rows'][R[0]].add('VF_1')                             # in the new catalog, in no source of the page
        for n in R:
            a['rows'][n].add('VF_3')                            # served as a catalog row too
        a['removed'].add('VF_2')
    r = world(causes)
    how = {x['cand_id']: (x['how'], x['refused']) for x in r['retired']['lost']}
    check('the report says why each left: held by the new catalog in no source of the page, its catalog row gone (refused at any '
          'S/N, as every served row), removed before, or only on the retired page', how['VF_1'] == (
              'the new catalog holds it, in no source on the page', True) and how['VF_3'] == ('its row left the catalog', True)
          and how['VF_2'] == ('removed from the served catalog before', True) and how['VF_4'] == (
              'only the former multiples chain showed it', True) and r['rows']['VF_3'] == list(R) and r['rows']['VF_1'] == [multi], (how, r['rows']))

    def twice(a, b):
        for cat, m in (('V_fsb', {'VF_8': 8.0}), ('V_multi', {'VF_8': 8.0, 'VF_9': 5.0})):
            a['sources'][(cat, '23MHz', 'J0080+0080')] = {'identity': '', 'members': frozenset(m), 'review_dirs': [''], 'snr': m}
        b['rows'][R[0]].add('VF_9')
    r = world(twice)
    s = [x for x in r['sources'] if x['source_id'] == 'J0080+0080']
    left = lambda k: [x['key'] for x in SR.unapproved(r, {k: 'R'})[1] if x['source_id'] == 'J0080+0080']
    check('a source of two catalogs that leaves is one loss, approved under either key, its detections named with it and no rows '
          'of their own', len(s) == 1 and s[0]['key'] == 'V_multi/23MHz:J0080+0080' and s[0]['also'] == ['V_fsb/23MHz:J0080+0080']
          and s[0]['members'] == ['VF_8', 'VF_9'] and s[0]['why'] == 'the former multiples chain showed VF_8 +8.00 sigma, VF_9 +5.00 sigma '
          '(2 detections, highest |S/N| 8.00); the new catalog holds VF_9, in no source on the page'
          and left('V_multi/23MHz:J0080+0080') == left('V_fsb/23MHz:J0080+0080') == [] and left('V_fwb/23MHz:J0080+0080')
          and 'VF_8' not in r['rows'] and SR.approval_use({'V_fsb/23MHz:J0080+0080': 'R'}, dict(served, sources=dict(
              served['sources'], **{})), r)[1] == [], (s, r['rows']))

    # ... with its queue entry; and what the comparison counts before the retired pages are judged
    at = {}

    def queued(a, b):
        twice(a, b)
        a['queues']['queue_p3s3_V_multi.txt'][('J0080+0080', '23MHz')] = ['x']
        at.update(a=a)
    r = world(queued)
    both = ('V_multi/23MHz:J0080+0080', 'V_fsb/23MHz:J0080+0080')
    mine = lambda lines: [l for l in lines if 'V_multi/23MHz:J0080+0080 ' in l and l.startswith(('  source ', '  queue '))]
    for k in both:
        ap = {k: 'R-TEST'}
        lines = mine(SR.report(r, ap))
        check(f'... the approval of {k} covers the source and its queue entry, both lines say so, and it is neither stale nor '
              f'unused', not [x for x in sum(SR.unapproved(r, ap)[1:], []) if 'J0080+0080' in x['key']] and len(lines) == 2
              and all('approved (R-TEST)' in l for l in lines) and SR.approval_use(ap, at['a'], r) == ([], []),
              (lines, SR.approval_use(ap, at['a'], r)))
        lines = mine(SR.report(r, {}, {k: {('P3SY', 'R-TEST')}}))
        check(f'... and an approval of another run for {k} is named on both', len(lines) == 2 and all(
            'NOT APPROVED - an approval keyed to Run_P3SY (R-TEST) matches this loss' in l for l in lines), lines)

    def counted(a, b):
        a['removed'].add('VF_2')                                # 7.0 sigma, of a source that stays: refused as a row
        a['rows'][R[1]].add('VF_3')                             # -6.9 sigma, lost from a served file too
    r = world(counted)
    check('a detection that the retired page\'s check refuses is a lost row, not one removed before; one that a served file lost '
          'stays a lost row at any S/N', r['rows'].get('VF_2') == [multi] and 'VF_2' not in r['removed_before']
          and r['rows'].get('VF_3') == [R[1], multi], (r['rows'], r['removed_before']))
    a = copy.deepcopy(served)
    a['sources'] = {k: v for k, v in a['sources'].items() if k[0] not in retired.CATALOGS}
    a['queues']['queue_p3s3_V_multi.txt'][('J0095+0095', '23MHz')] = ['x']
    keys = {'V/23MHz:J0095+0095': 'R-TEST', 'V_multi/23MHz:J0095+0095': 'R-TEST'}
    check('a served version without the fork: an entry of its multiples queue is approved by the key of the main catalog, and the '
          'key of the former catalog names nothing', SR.approval_use(keys, a, SR.compare(a, new)) == (['V_multi/23MHz:J0095+0095'], []),
          SR.approval_use(keys, a, SR.compare(a, new)))

    def two_values(a, b):
        for sid, x, y in (('J0081+0081', 6.5, 7.5), ('J0082+0082', -7.5, 6.5), ('J0083+0083', 7.5, None), ('J0084+0084', 6.5, 6.9)):
            for cat, v in (('V_multi', x), ('V_fsb', y)):
                m = {'VF_' + sid[1:5]: v}
                a['sources'][(cat, '23MHz', sid)] = {'identity': '', 'members': frozenset(m), 'review_dirs': [''], 'snr': m}
    r = world(two_values)
    check('a detection with another S/N in each catalog is judged by the larger |S/N|', [
        x['source_id'] for x in r['sources'] if x['source_id'].startswith('J008')] == ['J0081+0081', 'J0082+0082', 'J0083+0083']
          and 'V_multi/23MHz:J0084+0084' in [x['key'] for x in r['retired']['below']], r['sources'])

    def rows(a, b):
        a['queues']['queue_p3s3_V.txt'].pop(('J0002+0002', '23MHz'))        # in the catalog, not on the served page
        for cat, band, sid, m in (('V', 'Red', 'J0090+0090', 'VD_90'), ('V_multi', '27MHz', 'J0091+0091', 'VD_91'),
                                  ('V_multi', '32MHz', 'J0092+0092', 'VD_92')):
            a['sources'][(cat, band, sid)] = {'identity': 'J0090+0090', 'members': frozenset([m]), 'review_dirs': [''], 'snr': {m: 9.0}}
            a['queues'][f'queue_p3s3_{cat}.txt'][(sid, band)] = ['x']
        b['sources'][('V', '27MHz', 'J0093+0093')] = {'identity': 'J0093+0093', 'members': frozenset(['VD_91']), 'review_dirs': ['']}
        b['queues']['queue_p3s3_V.txt'][('J0093+0093', '27MHz')] = ['x']
    r = world(rows)
    check('a page row is one identity over its bands and both samples: it stays by a detection of any of them; a source that the '
          'served queue does not name is no row', r['retired']['rows']['V'] == {'both': [2, 0], 'main': [1, 0],
                                                                              'multiples': [1, 0]}, r['retired']['rows'])

    def held(a, b):
        b['sources'][('V_fwb', 'Red', 'J0001+0001')] = copy.deepcopy(a['sources'][('V_fwb', 'Red', 'J0001+0001')])
    r = world(held)
    check('a new version that still holds a catalog of the fork: no loss is judged as a retired page\'s (each refused as any)',
          'retired' not in r and {s['key'] for s in r['sources']} >= {'V_multi/23MHz:J0003+0004', 'I_multi/Green:J0050+0050'},
          r['sources'])
    # a source of the main page that leaves is a loss as before, whatever it was in the fork
    Z = make_run(f'{TMP}/gate/short/Run_P3SX', main=[m for m in MAIN if m[3] != 'J0003+0003'], fork=False)
    v = main_view(Z)
    for st in ('V', 'I'):
        retired.chain_queue(Z, st, *v[st])
    why, _ = gate(Z, [('P3SX', 'I_multi/Green:J0060+0060', 'R-TEST')])
    check('a main source that leaves refuses, and its fork source with it (a member at 7 sigma is served nowhere)',
          why.startswith('REFUSED') and 'source V/23MHz:J0003+0003 ' in why and 'source V_multi/23MHz:J0003+0004 ' in why, why)
    src = lambda **snr: {'members': frozenset(snr), 'snr': snr, 'cats': ['I_multi']}
    page = lambda band, sid, *m: retired.Shown({'sources': {('I', band, sid): {'members': frozenset(m)}},
                                                'queues': {'queue_p3s3_I.txt': {(sid, band): 'x'}}})
    kind = lambda key, u, now: retired.classify(key, u, now, 7.0)[0]
    none = page('Red', 'J2', 'z')
    check('a member without a measured S/N is not "below"', kind(('I', 'Red', 'J1'), src(a=5.0, b=None), none) == 'other')
    check('a negative Stokes V S/N counts by its size, and exactly 7 sigma is not "below"', [
        kind(('V', 'Red', 'J1'), src(a=v), none) for v in (-7.4, -7.0, 7.0, -6.999, 6.999)]
        == ['other', 'other', 'other', 'below', 'below'])
    check('a source without members is not "below"', kind(('I', 'Red', 'J1'), src(), none) == 'other')
    check('... and is on the page only as the source of its own name', kind(('I', 'Red', 'J2'), src(), none) == 'main')
    check('the same member in another band is not on the main page', kind(('I', 'Red', 'J1'), src(a=9.0),
          page('Green', 'J1', 'a')) == 'other' and kind(('I', 'Green', 'J1'), src(a=9.0), page('Green', 'J9', 'a')) == 'main')
    got = retired.classify(('I', 'Red', 'J2'), src(a=9.0), none, 7.0)
    check('a source of the same name that holds none of its detections is another source, and the words say so', got[0] == 'other'
          and "the page's source of the name J2 holds none of them" in got[2], got)
    off = retired.Shown({'sources': {('I', 'Red', 'J1'): {'members': frozenset(['a'])}}, 'queues': {'queue_p3s3_I.txt': {}}})
    check('a source of the main catalog that the page\'s queue does not name is not on the page',
          kind(('I', 'Red', 'J1'), src(a=9.0), off) == 'other')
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
          and len([s for s in r['sources'] if s['catalog'] in retired.CATALOGS]) == len(FORK), r['sources'])


def test_gate_removed_before():
    """The gate, with the real split, on fork sources whose EVERY detection the served version's own removal record names
    (1,546 served sources of the deep run held such a detection at 7 sigma or more on 2026-12-22): the source is judged as any
    other of the fork - nothing of it leaves unnamed (review of #319, 2026-12-22)."""
    def runs(name, edit=None):
        out = []
        for side in ('served', 'new'):
            U = make_run(f'{TMP}/before/{name}/{side}/Run_P3SX', fork=False)
            if side == 'served':
                add_catalog(f'{U}/views/source_catalogs_I_multi', 'Red', [('J0090+0090', [('IF_90', 8.0), ('IF_91', 5.0)], {}),
                                                                          ('J0091+0091', [('IF_92', -6.5)], {})])
                add_catalog(f'{U}/source_catalogs_I_fsb', 'Red', [('J0091+0091', [('IF_92', -6.5)], {})])
                write(f'{U}/{SR.REMOVED_FILE}', 'cand_id\nIF_90\nIF_91\nIF_92\n')
            v = main_view(U)
            for st in ('V', 'I') if side == 'new' else ():
                retired.chain_queue(U, st, *v[st])
            out.append(U)
        return out
    S, W = runs('a')
    root = f'{TMP}/before/root'
    os.makedirs(f'{root}/Run_P3SX')

    def gate(*keys):
        with patched((CFG.paths, CFG.serve.RUN_ROOT_KEY['deep'], root)):
            g = SR.gate(S, S, [('P3SX', k, 'R-TEST') for k in keys], 'P3SX', checked=RULINGS)
            try:
                return g(W)[1], g.lines
            except Refusal as e:
                return f'REFUSED {e}', str(e).split('\n')
    key = 'I_multi/Red:J0090+0090'
    why, text = gate()
    check('a fork source whose every detection was removed before, one at 8 sigma: refused under its key, its detections and '
          'their S/N named, and no rows', why.startswith('REFUSED') and 'NOT approved: 0 rows, 1 sources, 0 queue' in why
          and any(l.startswith(f'  source {key} (identity J0090+0090) NOT APPROVED') and 'removed from the served catalog '
                  'before: IF_90, IF_91; the former multiples chain showed IF_90 +8.00 sigma, IF_91 +5.00 sigma (2 detections, '
                  'highest |S/N| 8.00)' in l for l in text), why)
    check('... the one whose only detection is below 7 sigma leaves by the ruling, named', any(l.startswith(
        '  former multiples chain, below 7 sigma: I_multi/Red:J0091+0091 leaves (1 detections, highest |S/N| 6.50)') for l in text)
          and any(l == '  former multiples chain, lost detection: IF_92 (-6.50 sigma, Red) of I_multi/Red:J0091+0091: removed '
                  'from the served catalog before; below 7 sigma, leaves by the ruling' for l in text), why)
    said = (f'  3 detections of 2 served sources were removed from the served catalog before ({SR.REMOVED_FILE} of the served '
            'version names them): no approval as rows, each named with its source below; the check of the retired multiples '
            'pages judged their sources')
    check('... and the report counts the detections removed before', text.count(said) == 1, text[:6])
    ok, lines = gate(key)
    check('... passes with an approval of the source', not ok.startswith('REFUSED') and '0 rows, 1 sources' in ok
          and ok.endswith('; ' + said.strip()), ok)
    note = lambda k, words: f'  note: approval {k} (R-TEST) names something served that {words}: unused'
    ruled = 'leaves with the former multiples chain by the ruling'
    with_source = f'leaves the page with its lost source {key}, which the approval of that source decides'
    want = {'IF_90': with_source, 'IF_91': with_source, 'IF_92': ruled, 'I_multi/Red:J0091+0091': ruled,
            'I_fsb/Red:J0091+0091': ruled, 'VD_1': 'the new version still serves',
            'V/Red:J0001+0001': 'the new version still serves'}
    ok, lines = gate(key, *want)
    check('an approval of a detection removed before, of either key of a source that leaves by the ruling, or of what stays is '
          'unused, never stale; the note says what became of what it names', not ok.startswith('REFUSED') and sorted(
              l for l in lines if l.startswith('  note: approval ')) == sorted(note(k, w) for k, w in want.items()), (ok, lines))
    why, text = gate('IF_90')
    check('... an approval of its detection does not approve the source', why.startswith('REFUSED') and note('IF_90', with_source)
          in text and 'NOT approved: 0 rows, 1 sources' in why, why)


def test_later_publish():
    """Once the served version holds nothing of the fork: the chain is the main catalog's own queue."""
    def run_of(name, main):
        U = make_run(f'{TMP}/later/{name}/Run_P3SX', main=main, fork=False)
        v = main_view(U)
        for st in ('V', 'I'):
            retired.chain_queue(U, st, *v[st])
        return U, SR.read_state(U)
    S, served = run_of('served', MAIN)

    def judge(name, main, *keys):
        U, new = run_of(name, main)
        res = SR.assess(served, new, {k: 'R' for k in keys})
        rows, srcs, qs = SR.unapproved(res, {k: 'R' for k in keys})
        return res, sorted(rows), [x['key'] for x in srcs], [(x['queue'], x['key']) for x in qs]
    res, rows, srcs, qs = judge('same', MAIN)
    check('the same version again: nothing lost', not (rows or srcs or qs) and 'retired' not in res, (rows, srcs, qs))
    single = [m[:5] + ('0',) for m in MAIN]
    res, rows, srcs, qs = judge('emptied', single)
    check('a version whose chains are emptied (no source flagged) refuses every entry, under the key of the main catalog',
          not rows and not srcs and qs == [('queue_p3s3_V_multi.txt', 'V/Red:J0001+0001'),
                                           ('queue_p3s3_V_multi.txt', 'V/23MHz:J0003+0003'),
                                           ('queue_p3s3_I_multi.txt', 'I/Green:J0004+0004')], (rows, srcs, qs))
    res, rows, srcs, qs = judge('shrunk', [m if m[3] != 'J0001+0001' else m[:5] + ('0',) for m in MAIN])
    check('... one source fewer in the chain, still on the page: that entry', not rows and not srcs
          and qs == [('queue_p3s3_V_multi.txt', 'V/Red:J0001+0001')], (rows, srcs, qs))
    out = judge('shrunk', [m if m[3] != 'J0001+0001' else m[:5] + ('0',) for m in MAIN], 'V/Red:J0001+0001')
    check('... approved under that one key', out[1:] == ([], [], []) and not out[0]['stale'], out)
    less = [m for m in MAIN if m[3] != 'J0003+0003']
    res, rows, srcs, qs = judge('removed', less)
    check('a multiple that leaves the page is a lost source and an entry of both queues', srcs == ['V/23MHz:J0003+0003'] and {
        k for _, k in qs} == {'V/23MHz:J0003+0003'} and {q for q, _ in qs} == {'queue_p3s3_V.txt', 'queue_p3s3_V_multi.txt'},
        (rows, srcs, qs))
    out = judge('removed', less, 'V/23MHz:J0003+0003', *rows)
    check('... and one approval of the source covers it in both', out[1:] == ([], [], []) and not out[0]['stale'], out)
    # the same source under another name (its identity and its detections)
    res, rows, srcs, qs = judge('renamed', [m if m[3] != 'J0003+0003' else m[:3] + ('J0003+0009',) + m[4:] for m in MAIN])
    check('a renamed multiple is a rename: no loss in the catalog or in either queue', not (rows or srcs or qs)
          and res['renamed'] == 1, (rows, srcs, qs, res['renamed']))


# ------------------------------------------------------------------------------------------------------------------------
# 5. the registry, 6. the server
# ------------------------------------------------------------------------------------------------------------------------


def rev(i, title, **kw):
    return dict(dict(id=f'p{i}', kind='review', code='/x/ops/classify_transients.py',
                     argv=['--run', '/data99/r/Run_P3SX', '--queue', 'q.txt', '--title', title], env={}, legacy_port=i,
                     greenlit=False, inspection_legacy_port=None, inspection_title=None, title=title), **kw)


def at(chain=(), page=()):
    return {'chain': list(chain), 'page': list(page)}


# where the retired pages' sources are now, as retired.placements gives it (one band each, unless said)
PLACED = {'J0001+0001': {'ra': 10.5, 'dec': -0.25, 'bands': {'Red': at(chain=['J0001+0001'])}},
          'J0003+0004': {'ra': 11.0, 'dec': 0.5, 'bands': {'23MHz': at(chain=['J0003+0003'], page=['J0003+0005']),
                                                         '27MHz': at()}},
          'J0007+0007': {'ra': 12.0, 'dec': 1.5, 'bands': {'Red': at(page=['J0007+0007'])}},
          'J0008+0008': {'bands': {'Red': at()}}}
GONE = [dict(id='p8772', successor='p8766', legacy_ports=[8772, 8793], text='The deep Stokes V multiples page was retired.',
             was='Run_P3SX', sources=PLACED, as_of='2026-12-24'),
        dict(id='p8773', successor='p8768', legacy_ports=[8773, 8794], text='gone', was='Run_P3SX', sources={}, as_of=None)]


def registry(name):
    """A registry directory: the four deep pages served and registered; the pinned entries are older ones of the same pages."""
    d = f'{TMP}/{name}'
    site = f'{TMP}/{name}_site'
    write(f'{site}/index.html', '<html><body><a href="http://localhost:8772/">multiples</a>'
                                '<a href="http://localhost:8766/">V</a></body></html>')
    hub = dict(id='hub', kind='static', root=site, greenlit=False)
    pages = [rev(8766, 'V'), rev(8768, 'I'), rev(8772, 'V multiples', inspection_legacy_port=8793),
             rev(8773, 'I multiples', inspection_legacy_port=8794)]
    old = [dict(e, title=f'pinned {e["title"]}') for e in pages]
    for f, x in (('registry.json', [hub] + pages), ('registered_pages.json', pages), ('pinned_pages.json', [hub] + old)):
        write(f'{d}/{f}', json.dumps({'pages': x}, indent=1))
    write(f'{d}/greenlit_pages.json', json.dumps({'pages': {'p8766': {'since': 't'}, 'p8772': {'since': 't'}}}))
    return d


FILES = ('registry.json', 'registered_pages.json', 'pinned_pages.json')


def pages_of(d, f):
    return json.load(open(f'{d}/{f}'))['pages']


def ids_of(d):
    return {f: [e['id'] for e in pages_of(d, f)] for f in FILES}


def titles(d, f='registry.json'):
    return {e['id']: e.get('title') for e in pages_of(d, f) if e['id'] != 'hub'}


def reseed(d):
    """The 15-minute re-seed: registry.json made anew from the pinned entries and, over them, the registered ones."""
    out = {e['id']: e for f in ('pinned_pages.json', 'registered_pages.json') for e in pages_of(d, f)}
    write(f'{d}/registry.json', json.dumps({'pages': list(out.values())}, indent=1))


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
    check('... their former entries, as served (not the older pinned ones), in the record', [
        (e['id'], e['title']) for e in res['retired']] == [('p8772', 'V multiples'), ('p8773', 'I multiples')], res['retired'])
    check('... Gregg\'s greenlit list as it was', open(f'{d}/greenlit_pages.json').read() == raw['greenlit_pages.json'])
    got = json.load(open(f'{d}/{TP.RETIRED_FILE}'))['pages']
    check('... and the retired file: for the server the successor, the sources and the date; for the way back the entries of the '
          'page and of its main page as they were served', sorted(got) == ['p8772', 'p8773'] and [
              (r['successor'], r['entry']['title'], r['successor_entry']['title']) for _, r in sorted(got.items())]
          == [('p8766', 'V multiples', 'V'), ('p8768', 'I multiples', 'I')] and got['p8772']['sources'] == PLACED
          and got['p8772']['since'] and got['p8772']['as_of'] == '2026-12-24', got)
    for r in got.values():
        r['since'] = '2026-12-20'                       # retired some days ago; an older entry of the page pinned since
    write(f'{d}/{TP.RETIRED_FILE}', json.dumps({'pages': got}, indent=1, sort_keys=True))
    pin = json.load(open(f'{d}/pinned_pages.json'))
    write(f'{d}/pinned_pages.json', json.dumps(dict(pin, pages=pin['pages'] + [rev(8772, 'V multiples pinned')])))
    register.write(register.prepare(new, d, retire=GONE))
    again = json.load(open(f'{d}/{TP.RETIRED_FILE}'))['pages']
    check('a later publish keeps the former entries and the date of the retirement, whatever was pinned since; the pinned entry '
          'leaves', again == got and 'p8772' not in ids_of(d)['pinned_pages.json'], again)
    t = open(f'{d}/{TP.RETIRED_FILE}').read()
    register.write(register.prepare(new, d, retire=[dict(GONE[0], sources={}, text='other words', as_of=None), GONE[1]]))
    check('a later publish that cannot say where the sources are keeps the record (its sources, words, date and entries)', open(
        f'{d}/{TP.RETIRED_FILE}').read() == t)
    moved = {'J0001+0001': {'ra': 10.5, 'dec': -0.25, 'bands': {'Red': at(page=['J0001+0002'])}}}
    register.write(register.prepare([rev(8766, 'V newer'), rev(8768, 'I newer')], d, retire=[
        dict(GONE[0], sources=moved, as_of='2026-12-31'), GONE[1]]))
    now, before = json.load(open(f'{d}/{TP.RETIRED_FILE}'))['pages']['p8772'], got['p8772']
    check('... one that can say it updates the sources and their date, and keeps the former entries and the date of the '
          'retirement', now['sources'] == moved and now['as_of'] == '2026-12-31'
          and all(now[k] == before[k] for k in ('entry', 'successor_entry', 'since')), now)
    t = open(f'{d}/{TP.RETIRED_FILE}').read()
    register.write(register.prepare(new, d))
    check('a registration that retires nothing leaves the file', open(f'{d}/{TP.RETIRED_FILE}').read() == t)
    register.register([res['retired'][0]], d)
    left = ids_of(d)
    check('the former entry registered again is served, and no longer retired', 'p8772' in left['registry.json']
          and sorted(json.load(open(f'{d}/{TP.RETIRED_FILE}'))['pages']) == ['p8773'], left)
    e2 = f'{TMP}/reg2'
    os.makedirs(e2)
    write(f'{e2}/registry.json', json.dumps({'pages': [rev(8766, 'V')]}))
    register.register([rev(8766, 'V2')], e2)
    check('a registry without retired pages gets neither a retired nor a pinned file', sorted(os.listdir(e2))
          == ['.registry.lock', 'registered_pages.json', 'registry.json'], os.listdir(e2))
    # a retired file or a pinned file that cannot be read stops the registration that retires, no other one
    for i, (name, what, text) in enumerate([(f, *x) for f, other in ((TP.RETIRED_FILE, '{"pages": []}'), (
            'pinned_pages.json', '{"pages": [{"title": "no id"}]}')) for x in (
                ('cut short', '{"pages": {"p8772"'), ('of another form', other), ('of no table', '[]'), ('empty', ''))]):
        d = registry(f'bad_{i}')
        write(f'{d}/{name}', text)
        raw = {f: open(f'{d}/{f}').read() for f in os.listdir(d)}
        why = refusal(register.prepare, new, d, retire=GONE)
        check(f'{name} {what}: a registration that retires pages refuses with a sentence, nothing written',
              name in why and 'cannot be read' in why and 'repair it or move it aside' in why and 'nothing written' in why
              and {f: open(f'{d}/{f}').read() for f in os.listdir(d)} == raw, why)
        err, sys.stderr = sys.stderr, io.StringIO()
        try:
            why = refusal(register.register, [rev(8990, 'another tier')], d)
            said = sys.stderr.getvalue()
        finally:
            sys.stderr = err
        check('... another tier\'s registration goes on, says so, and leaves the file as it is', why == ''
              and 'p8990' in titles(d) and 'goes on without that file' in said and name in said
              and open(f'{d}/{name}').read() == text, (why, said))
    # the plan's pages as retire= takes them
    pages = [types.SimpleNamespace(key=k, port=p, twin=t, stokes=k[0]) for k, p, t in (('V', 8766, 8796), ('I', 8768, 8797))]
    gone = [types.SimpleNamespace(key=k, port=p, twin=t, stokes=k[0]) for k, p, t in (('V-multi', 8772, 8793),
                                                                                      ('I-multi', 8773, 8794))]
    plan = types.SimpleNamespace(run_name='Run_P3SX', all_pages=pages, retired=gone)
    r = retired.registry_pages(plan, gone, {'V-multi': PLACED})
    check('the retirement\'s entries: id, successor, both old ports, the run and the sources', [
        (x['id'], x['successor'], x['legacy_ports'], x['was'], x['sources']) for x in r] == [
            ('p8772', 'p8766', [8772, 8793], 'Run_P3SX', PLACED), ('p8773', 'p8768', [8773, 8794], 'Run_P3SX', {})]
          and r[0]['as_of'] and r[1]['as_of'] is None, r)
    check('... words that say how many sources are in the chain sample, outside it, and not on the page',
          r[0]['text'].endswith(f'On {r[0]["as_of"]}, of the 5 sources of the retired page (one per name and band), 2 were still '
                                f'in that sample, 1 were on page p8766 outside it, and 2 were no longer on page p8766.')
          and r[1]['text'].endswith('multiples rule.') and ' On ' not in r[1]['text'], [x['text'] for x in r])
    P = {k: CFG.serve.PAGES[('deep', k)] for k in ('V', 'I', 'V-multi', 'I-multi')}
    check('... that the main page showed the same sources: its former multiples chain is the retired page\'s queue and catalog', all(
        P[k]['mchain_queue'] == P[f'{k}-multi']['queue'] and P[k]['mchain_catalog'] == P[f'{k}-multi']['catalog'] for k in 'VI')
          and all('Its sources were also the "multiples chain" sample of page p' in x['text'] for x in r), P)


class Cut(Exception):
    """The process ends here."""


def cut_after(n, order=None):
    """register.atomic_write that ends the process after its ``n``-th write (0: before the first)."""
    real, k = register.atomic_write, [0]

    def w(path, obj):
        if k[0] == n:
            raise Cut(path)
        real(path, obj)
        k[0] += 1
        if order is not None:
            order.append(os.path.basename(path))
    return patched((register, 'atomic_write', w))


def test_crash_points():
    """A registration cut short after any one of its writes, with and without a re-seed before it is repeated."""
    new = [rev(8766, 'V new'), rev(8768, 'I new')]
    order = [TP.RETIRED_FILE, 'pinned_pages.json', 'registered_pages.json', 'registry.json']
    d, got = registry('crash_order'), []
    with cut_after(99, got):
        register.write(register.prepare(new, d, retire=GONE))
    check('the order of the writes: the retired file first, the registry last', got == order, got)
    want = ids_of(d), {i: (r['entry'], r['successor_entry']) for i, r in register.retired_entries(d).items()}
    served = {e['id']: e for e in pages_of(registry('crash_served'), 'registry.json')}
    check('(the entries to keep are those that were served)', want[1] == {
        'p8772': (served['p8772'], served['p8766']), 'p8773': (served['p8773'], served['p8768'])}, want[1])
    for n in range(5):
        for seed in (False, True):
            d = registry(f'crash_{n}_{int(seed)}')
            before = open(f'{d}/registry.json').read()
            when = (f'cut after {["no write", *order][n]}' if n < 4 else 'complete, its record lost') + (
                ', then a re-seed' if seed else '')
            try:
                with cut_after(n):
                    register.write(register.prepare(new, d, retire=GONE))
                cut = False
            except Cut:
                cut = True
            kept = register.retired_entries(d)
            check(f'{when}: until the registry is written the four pages are served as they were; every entry that a file no '
                  f'longer holds is in the retired file', cut == (n < 4) and (n == 4 or open(f'{d}/registry.json').read()
                                                                             == before)
                  and (n == 0 or {i: (r['entry'], r['successor_entry']) for i, r in kept.items()} == want[1]), kept)
            if seed:
                reseed(d)
            res = register.write(register.prepare(new, d, retire=GONE))
            check('... repeated: the same registry, and the former entries as they were served', ids_of(d) == want[0]
                  and titles(d) == {'p8766': 'V new', 'p8768': 'I new'} and {
                      i: (r['entry'], r['successor_entry']) for i, r in register.retired_entries(d).items()} == want[1]
                  and len(res['entries']) == 2, (ids_of(d), titles(d), register.retired_entries(d)))
    # the way back, cut short the same way
    order = ['registered_pages.json', 'registry.json', TP.RETIRED_FILE]
    for n in range(4):
        for seed in (False, True):
            d = registry(f'back_{n}_{int(seed)}')
            register.write(register.prepare(new, d, retire=GONE))
            rec = register.retired_entries(d)
            back = [x for r in rec.values() for x in (r['entry'], r['successor_entry'])]
            got = []
            try:
                with cut_after(n, got):
                    register.register(back, d)
            except Cut:
                pass
            check(f'the former entries registered again, cut after {["no write", *order][n]}: the retired file keeps them until '
                  f'the registry holds them', got == order[:n] and (n == 3 or register.retired_entries(d) == rec), got)
            if seed:
                reseed(d)
            register.register(back, d)
            check('... repeated' + (' after a re-seed' if seed else '') + ': the four pages as they were served, none retired',
                  titles(d) == {'p8766': 'V', 'p8768': 'I', 'p8772': 'V multiples', 'p8773': 'I multiples'}
                  and register.retired_entries(d) == {}, (titles(d), register.retired_entries(d)))


def test_register_pages():
    """flow.register_pages hands the plan's retired pages to the ONE registration, each with its own main page only."""
    import contextlib
    seen = {}

    def prepare(entries, d, **kw):
        seen.update(entries=entries, kw=kw)
        raise Refusal('stop here')
    pg = types.SimpleNamespace(key='V', port=8766, twin=8796, stokes='V', unit='V')
    other = types.SimpleNamespace(key='I', port=8768, twin=8797, stokes='I', unit='I')
    gone = [types.SimpleNamespace(key='V-multi', port=8772, twin=8793, stokes='V'),
            types.SimpleNamespace(key='I-multi', port=8773, twin=8794, stokes='I')]
    for label, retire, on in (('both', gone, (pg, other)), ('V only', gone, (pg,)), ('none', [], (pg, other))):
        plan = types.SimpleNamespace(run_name='Run_P3SX', all_pages=[pg, other], retired=retire, tier='deep', pages=[pg, other],
                                     family='review',
                                     log_path=f'{TMP}/rp.log', parity=False, U=f'{TMP}/rp')
        with patched((register, 'prepare', prepare), (register, 'listeners', lambda plan: (1, 2)),
                     (register, 'registry_dir', lambda plan: f'{TMP}/rpd'), (register, 'check_server', lambda ports, d: {}),
                     (register, 'registry_lock', lambda d: contextlib.nullcontext())):
            flow.register_pages(Run('serve', ['test'], f'{TMP}/rec_rp_{label.replace(" ", "_")}', CFG, config_sections=None),
                                plan, lambda u: ([(x, f'{TMP}/rp', {'id': f'p{x.port}'}, None, []) for x in on],
                                                 {x.key: 'refused' for x in (pg, other) if x not in on}), 'reg', inc_log=False,
                                retired_sources={'V-multi': PLACED})
        seen[label] = [(x['id'], x['successor'], x['sources']) for x in (seen.get('kw') or {}).get('retire', [])]
        seen['kw'] = None
    check('the retired pages reach the registration with their sources; a plan without any passes none', seen['both']
          == [('p8772', 'p8766', PLACED), ('p8773', 'p8768', {})] and seen['none'] == [], seen)
    check('... Stokes I refused: only the retired page whose main page is registered now leaves', seen['V only']
          == [('p8772', 'p8766', PLACED)], seen['V only'])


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

    def link(sid, q=''):
        return f'<a href="/p/p8766/source/{sid.replace("+", "%2B")}{q}">'
    s, b = get('/p/p8772/source/J0001+0001')
    q = '?ra=10.5&amp;dec=-0.25&amp;was=Run_P3SX'
    check('... a source in the chain sample: said so, linked with its position', s == 410 and '<p>J0001+0001, Red: on 2026-12-24 '
          'its detections were on page p8766, in the "multiples chain" sample as ' + link('J0001+0001', q) + 'J0001+0001</a>.</p>'
          in b and 'no longer on page' not in b and 'nearest' not in b, (s, b))
    s, b = get('/p/p8772/source/J0007+0007')
    q = '?ra=12.0&amp;dec=1.5&amp;was=Run_P3SX'
    check('... one on the page outside the chain sample', s == 410 and 'on page p8766, outside the "multiples chain" sample as '
          + link('J0007+0007', q) in b and 'in the "multiples chain" sample as' not in b, (s, b))
    s, b = get('/p/p8772/source/J0003+0004')
    q = '?ra=11.0&amp;dec=0.5&amp;was=Run_P3SX'
    check('... one under other names, and in a band where it is not on the page: each said, and the page\'s sources nearest to '
          'its position offered', s == 410 and 'J0003+0004, 23MHz: on 2026-12-24 its detections were on page p8766, in the '
          '"multiples chain" sample as ' + link('J0003+0003', q) + 'J0003+0003</a>; outside the "multiples chain" sample as '
          + link('J0003+0005', q) in b and 'J0003+0004, 27MHz: on 2026-12-24 its detections were no longer on page p8766.' in b
          and link('J0003+0004', q) + 'The sources of page p8766 nearest to the position of J0003+0004</a>' in b, (s, b))
    s, b = get('/p/p8772/source/J0008+0008')
    check('... one that is not on the page and has no position: no link that claims it', s == 410
          and 'its detections were no longer on page p8766.' in b and 'source/J0008' not in b, (s, b))
    r = {'sources': {'<b>': {'pos': None, 'bands': {'<i>': {'chain': [], 'page': []}}}}, 'as_of': '<u>'}
    check('... a recorded name, band and date are escaped too', TP._retired_source_lines(r, '<b>', 'p8766', '/p/p8766')
          == ['&lt;b&gt;, &lt;i&gt;: on &lt;u&gt; its detections were no longer on page p8766.'])
    s, b = get('/p/p8772/source/%3Cscript%3E')
    check('... an unknown name: linked without a position, escaped, and said to be unknown', s == 410 and '<script>' not in b
          and 'href="/p/p8766/source/%3Cscript%3E"' in b and 'held no source of this name when it was retired' in b, b)
    s, b = get('/p/p8773/source/J0001+0001')
    check('... a retired page recorded without its sources claims nothing about them', s == 410 and 'held no source' not in b
          and '/p/p8768/source/J0001%2B0001"' in b, b)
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


# ------------------------------------------------------------------------------------------------------------------------
# 7. one deep publish end to end, and the way back
# ------------------------------------------------------------------------------------------------------------------------


def test_publish():
    """lib/serve/deep.run on a versioned run that serves the fork: convert, a refused publish, the publish, the way back, the
    next publish. Real: the views stage's own code, the gate, the seal, the switch, the registration. Stand-ins: the launcher's
    queue builder, the page index, the test stage, the App probe, the two-port server and the hub."""
    from exopipe.phase3.lib.serve import exclusion_gate, scripts, servers
    T = f'{TMP}/publish'
    label, U = 'P3SX', f'{T}/deep/Run_P3SX'
    make_run(U)
    main_view(U)
    # the served chains and views are the fork's (make_run); the main page's queue names the main sources
    raw = {st: open(f'{U}/judgements/queue_p3s3_{st}_multi.txt').read() for st in ('V', 'I')}
    d, calls, hits = f'{T}/registry', [], {}

    def argv(st, multi=False):
        x = f'_{"multi" if multi else ""}'.rstrip('_')
        cat = f'views/source_catalogs_{st}_multi' if multi else f'source_catalogs_{st}'
        return ['--run', U, '--queue', f'{U}/judgements/queue_p3s3_{st}{x}.txt', '--catalog-dir', f'{U}/{cat}'] + (
            [] if multi else ['--mchain-queue', f'{U}/judgements/queue_p3s3_{st}_multi.txt', '--mchain-catalog-dir',
                              f'{U}/views/source_catalogs_{st}_multi'])
    former = [rev(8766, 'V', argv=argv('V'), inspection_legacy_port=8796), rev(8768, 'I', argv=argv('I'), inspection_legacy_port=8797),
              rev(8772, 'V multiples', argv=argv('V', True), inspection_legacy_port=8793),
              rev(8773, 'I multiples', argv=argv('I', True), inspection_legacy_port=8794)]
    write(f'{d}/registry.json', json.dumps({'pages': former}))
    write(f'{d}/registered_pages.json', json.dumps({'pages': former}))
    write(f'{d}/pinned_pages.json', json.dumps({'pages': [dict(e, title='pinned') for e in former]}))
    write(f'{d}/greenlit_pages.json', json.dumps({'pages': {}}))

    def builder(name, args, **kw):
        assert name == 'stokes_queue', name
        stokes_queue(args[0], args[1])
        return types.SimpleNamespace(ok=True, reason=None, tail='')

    def index(u, R, publisher=False):
        write(f'{R}/page_index/manifest.json', '{}')

    def test_stage(run, p, state, name, root=None, probe=True):
        state['expected'].update({pg.key: {'n': 1, 'kind': 'x'} for pg in p.pages if pg.key not in state['refused']})

    def scan(pg, root, **kw):
        n = hits.get(pg.key, 0)
        return types.SimpleNamespace(hits=[1] * n, summary=lambda: f'{n} served rows of an excluded cell')

    def wait(port, entry, t, d=None, log=None):
        return {'entry': 'x', 'build_s': 0.1, 'waited_s': 0.1, 'states': ['built']}
    config = [(CFG.paths, 'PRODUCTION_ROOTS', (f'{T}/prod',)), (CFG.paths, CFG.serve.RUN_ROOT_KEY['deep'], f'{T}/deep')]
    stubs = config + [
        (scripts, 'ops_root', lambda: '/x/ops'), (scripts, 'interpreter', lambda key='default': sys.executable),
        (scripts, 'run', builder), (views, 'deep_merge_current', lambda U: (True, 'current')),
        (flow, 'build_page_index', index), (flow, 'test_stage', test_stage),
        (flow, '_index_current', lambda R: '' if os.path.isfile(f'{R}/page_index/manifest.json') else 'no index'),
        (flow, 'hub_stage', lambda run, p, s, remove=(): calls.append(('hub', tuple(remove)))),
        (flow, 'verify_stage', lambda run, p: calls.append(('verify',))),
        (register, 'registry_dir', lambda plan: d), (register, 'listeners', lambda plan: (1, 2)),
        (register, 'check_server', lambda ports, d: {}), (register, 'built_inspection', lambda st: []),
        (register, 'wait_built', wait), (servers, 'app_probe', lambda plan, pg, U, unit=None: {'n': 1, 'kind': 'x'}),
        (exclusion_gate, 'scan_server_page', scan),
        (flow, 'excl_note', lambda u, tier=None: None)]      # no exclusion list on a CI runner (not the subject)
    args = ns()

    def make():
        p = planmod.make(ns(), f'{T}/prod')
        p.out = f'{T}/out'                      # the records of this test's serves
        return p
    default = [s for s in deep.STAGES if s not in deep.DEFAULT_OFF]

    def serve(stages, approvals=(), plan=None):
        """(run, printed, refusal) of one serve invocation."""
        run, buf = Run('serve', ['test'], f'{T}/out', CFG, config_sections=None), io.StringIO()
        with patched((CFG.catalog_conform, 'APPROVED_SERVED_REMOVALS', tuple(approvals)),
                     (CFG.catalog_conform, 'APPROVED_SERVED_REMOVALS_FILES', ()),
                     (CFG.catalog_conform, 'APPROVALS_REASON_CHECKED', RULINGS)), redirect_stdout(buf):
            why = refusal(deep.run, args, run, plan or make(), stages)
        return run, buf.getvalue(), why

    def units(run):
        return {u.name: (u.status, u.reason) for u in run.units}

    def described(*more):
        buf = io.StringIO()
        with redirect_stdout(buf):
            deep.describe(make(), ['restore-pages', *more], args)
        return [l for l in buf.getvalue().split('\n') if 'restore-pages' in l or 'WOULD REFUSE: ' in l or 'pages retired' in l]
    with patched(*stubs):
        check('(the plan of this test is a production publish of its own scratch run)', make().U == U and not make().parity)
        run, _, why = serve(['convert'])
        v1 = versions.served(U)
        check('(converted: the served version holds the fork)', why == '' and v1 is not None and retired.fork_files(v1.run),
              (why, units(run)))
        why = refusal(deep.restore_stage, Run('serve', ['test'], f'{T}/out', CFG, config_sections=None), make())
        check('restore-pages before any retirement refuses: nothing recorded', 'records no retired page of the deep tier' in why, why)
        reg0 = open(f'{d}/registry.json').read()
        run, _, why = serve(default)
        got = units(run)['deep_Run_P3SX_switch']
        check('a publish without approvals refuses at the switch, naming the losses: the served version and the registry stay',
              got[0] == 'refused' and 'I_multi/Green:J0060+0060' in got[1] and 'row VF_2 (' in got[1]
              and versions.served(U).vid == v1.vid and open(f'{d}/registry.json').read() == reg0 and calls == [], got)
        need = [(label, k, 'R-TEST') for k in ('I_multi/Green:J0060+0060', 'I_multi/Green:J0070+0070', 'VF_1', 'VF_2', 'VF_4')]
        # an error inside the check of the retired pages is no pass, whatever is approved
        def broken(*a):
            raise KeyError('stand-in: the check of the retired pages fails')
        for name in ('page_rows', 'classify'):
            try:
                with patched((retired, name, broken)):
                    got = 'no error', serve(default, need)[2]
            except KeyError as e:
                got = str(e)
            check(f'an exception inside the check of the retired pages ({name}) stops the publish: nothing sealed, the served '
                  'version and the registry stay', 'the check of the retired pages fails' in got
                  and [v.vid for v in versions.all_versions(U)] == [v1.vid] and versions.served(U).vid == v1.vid
                  and open(f'{d}/registry.json').read() == reg0 and calls == [], (got, versions.all_versions(U)))
        run, said, why = serve(default, need)
        v2, st = versions.served(U), units(run)
        check('the publish passes with an approval of each: a new version without a product of the fork', why == ''
              and v2.vid != v1.vid and retired.leftovers(v2.run)[0] and st['deep_Run_P3SX_register'][0] == 'done', (why, st))
        check('... the retired pages left the registry in its registration, the main pages without a second catalog',
              sorted(titles(d)) == ['p8766', 'p8768'] and not any('--mchain-catalog-dir' in e['argv']
                                                                  for e in pages_of(d, 'registry.json')), titles(d))
        check('... and the hub rows of their tier leave', calls == [('hub', ('1-hour-multiples',)), ('verify',)], calls)
        rec = register.retired_entries(d)
        check('... their old links know where each source is now, from the version that was served', {
            i: {s: x['bands'] for s, x in r['sources'].items()} for i, r in rec.items()} == {
                'p8772': {'J0001+0001': {'Red': at(chain=['J0001+0001'])}, 'J0003+0004': {'23MHz': at(chain=['J0003+0003'])}},
                'p8773': {'J0005+0005': {'27MHz': at(page=['J0005+0005'])}, 'J0050+0050': {'Green': at()},
                          'J0060+0060': {'Green': at()}}} and rec['p8772']['sources']['J0001+0001']['ra'] == 10.5, rec)
        check('... with the entries they were served by, theirs and the main pages\'', [
            r[k] for _, r in sorted(rec.items()) for k in ('entry', 'successor_entry')]
            == [former[2], former[0], former[3], former[1]], rec)
        steps = (f'versions.switch({U!r}, versions.Version({v1.root!r}, {v1.vid!r}, {v1.name!r}))',
                 f'exopipe3 serve --tier deep --run {label} --stages restore-pages')
        check('the publish prints both steps of the way back', [l for l in said.split('\n') if 'the way back to version' in l
                                                               and all(x in l for x in steps)]
              and any(all(x in n for x in steps) for u in run.units for n in u.notes), said)
        # ---- the way back
        run, _, why = serve(['restore-pages'])
        check('restore-pages while U names the new version refuses, naming what is missing and the first step', why
              and f'the former entry of p8772 reads {U}/views/source_catalogs_V_multi, which the run does not hold' in why
              and f'{U} is to name that version first (the Python call versions.switch' in why
              and sorted(titles(d)) == ['p8766', 'p8768'], why)
        call = steps[0]                                     # the printed call is one that works: U names v1 again
        eval(call, {'versions': versions})
        check('the first step as printed points U at the former version, and forward again', versions.served(U).vid == v1.vid
              and versions.switch(U, v2)['current'].vid == v2.vid, versions.served(U))
        with pointed_at(U, v1):
            check('the dry form names what it would register', described() and 'the former entries of' in described()[0]
                  and all(f'p{i}' in described()[0] for i in (8766, 8768, 8772, 8773)), described())
            _, _, why = serve(['restore-pages', 'verify'])
            check('restore-pages named with another stage refuses', 'restore-pages runs alone (named with verify)' in why, why)
            check('... and its dry form says so, and that no page would be retired', not any('pages retired' in l for l in described())
                  and any('WOULD REFUSE: restore-pages runs alone' in l for l in described('verify'))
                  and not any('runs alone' in l for l in described()), described('verify'))
            p = make()
            p.parity = True
            check('a parity serve has nothing to restore', 'a parity serve retires no page' in refusal(
                deep.restore_stage, Run('serve', ['test'], f'{T}/out', CFG, config_sections=None), p))
            from exopipe.phase3.lib.serve import coalesce
            slot = types.SimpleNamespace(builder=lambda: {'pid': 7, 'host': 'h', 'utc': 't'})
            with patched((coalesce, 'slot_for', lambda U: slot)):
                _, _, why = serve(['restore-pages'])
            check('restore-pages while a publish runs refuses', f'a publish of {U} runs (pid 7 on h, since t)' in why, why)
            hits['V-multi'] = 3                     # a cell excluded since that version was served
            run, _, why = serve(['restore-pages'])
            got = units(run)['deep_Run_P3SX_restore_pages']
            check('a former page that shows an excluded cell refuses the way back of all four (nothing registered)',
                  got[0] == 'refused' and 'G17 serve-time exclusion gate, page V-multi: 3 served rows' in got[1]
                  and sorted(titles(d)) == ['p8766', 'p8768'], got)
            hits.clear()
            t = open(f'{d}/{TP.RETIRED_FILE}').read()
            for what, edit, want in (
                    ('a former entry of another run', lambda r: r['p8772']['entry']['argv'].__setitem__(1, '/x/Run_OTHER'),
                     'the former entry of p8772 serves /x/Run_OTHER'),
                    ('a record without the main page\'s entry', lambda r: r['p8773'].pop('successor_entry'),
                     'the record of p8773 keeps no former entry of p8768')):
                x = json.loads(t)
                edit(x['pages'])
                write(f'{d}/{TP.RETIRED_FILE}', json.dumps(x))
                _, _, why = serve(['restore-pages'])
                check(f'... {what} refuses', want in why, why)
            write(f'{d}/{TP.RETIRED_FILE}', t)
            run, _, why = serve(['restore-pages'])
            now = {e['id']: e for e in pages_of(d, 'registry.json')}
            check('restore-pages registers the four former entries in one change, and none is retired any more', why == ''
                  and {i: (e['title'], e['argv']) for i, e in now.items()} == {e['id']: (e['title'], e['argv']) for e in former}
                  and register.retired_entries(d) == {}, (why, units(run), now))
            check('... the chains the pages read are the served version\'s own', {
                st: open(f'{U}/judgements/queue_p3s3_{st}_multi.txt').read() for st in ('V', 'I')} == raw)
            check('... after it the hub keeps the rows of those pages', deep._hub_remove(make()) == ())
        # ---- the next publish retires them again
        calls.clear()
        run, _, why = serve(default)
        rec = register.retired_entries(d)
        check('the next publish retires the pages again, with the same former entries, without an approval of what left before',
              why == '' and sorted(titles(d)) == ['p8766', 'p8768'] and calls[0] == ('hub', ('1-hour-multiples',)) and [
                  r['entry']['argv'] for _, r in sorted(rec.items())] == [former[2]['argv'], former[3]['argv']]
              and all(r['sources'] for r in rec.values()), (why, units(run), rec))


class pointed_at:
    """U names the version ``v`` for a block (the link alone: versions.switch verifies the content each time)."""

    def __init__(self, U, v):
        self.U, self.v = U, v

    def point(self, target):
        tmp = self.U + '.tmp_link'
        os.symlink(target, tmp)
        os.replace(tmp, self.U)

    def __enter__(self):
        self.was = os.readlink(self.U)
        self.point(self.was.replace(versions.served(self.U).vid, self.v.vid))
        assert versions.served(self.U).vid == self.v.vid

    def __exit__(self, *a):
        self.point(self.was)


TESTS = (test_plan, test_chain, test_version, test_gate, test_gate_removed_before, test_later_publish, test_registry, test_crash_points,
         test_register_pages, test_server, test_publish)


def main():
    for t in TESTS:
        print(f'== {t.__name__}', flush=True)
        t()
    print(f'{N[0] - len(FAILED)} of {N[0]} checks passed' + ('' if not FAILED else ': FAILED ' + '; '.join(FAILED)))
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
