"""The page losses the 10-minute switch's gate approves by rule (lib/serve/tenmin_page_losses.py; Gregg 2026-12-25, answer 5):

  1. a lost source passes when every detection it lost has a named test or limit (each of the three single-detection tests and
     of the four limits), and refuses by name for any other cause, a test without its record, or values on the wrong side;
  2. a page row with a real-type label must not disappear (each journal; a label stored under an older name of the row counts
     too); one that stays, or a row labeled otherwise, passes and is named with every detection it loses;
  3. the versions compared are those of the pinned record: another row, S/N, LST, served source, or no record, and the rule
     approves nothing; nights appended since are named and change nothing; a changed record file refuses;
  4. the multiples pages: what the rule approves, and the losses made by the grouping, refused by kind;
  5. the counts per Stokes and cause, and each page row that differs from the record named with its cause or where it is shown;
  6. a source's entry for the builder's test: approved for that test alone;
  7. the committed entries, rulings and record.

Run: python3 tests/test_tenmin_page_losses.py [test names], or pytest. Scratch under tempfile.gettempdir() (TMPDIR)."""
import csv
import hashlib
import json
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import test_tenmin_removals as W                                 # noqa: E402  the fixtures of the gate's tests
from exopipe.phase3.config import CFG                            # noqa: E402
from exopipe.phase3.lib.serve import served_removals as SR       # noqa: E402
from exopipe.phase3.lib.serve import tenmin_page_losses as PL    # noqa: E402
from exopipe.phase3.lib.serve import tenmin_removals as TR       # noqa: E402

TMP = W.TMP = os.path.join(tempfile.gettempdir(), 'exopipe3_tests_tenmin_page_losses')
STACK, SIZE, BELOW = PL.SINGLE_TESTS
I, IM, V, VM = 'source_catalogs_I', 'source_catalogs_I_multi', 'source_catalogs_V', 'source_catalogs_V_multi'
QI, QM = 'queue_p3s3_I.txt', 'queue_p3s3_I_multi.txt'
KEEP = 'I1_13h_2025-04-01T00_23MHz_0000'                  # a detection every version keeps on its page
C = [f'I1_13h_2025-04-0{n}T01_23MHz_000{n}' for n in range(1, 10)]
TWIN, C32 = 'I1_13h_2025-04-01T01_23MHz_0091', 'I1_13h_2025-04-04T01_32MHz_0004'   # C[0]'s image again; another band and night
RO, RL = 'R-TEST-ROWS', 'R-TEST-LIMITS'
CHK = {RO: None, 'R-TEST-NAMED': SR.PER_ENTRY}


def page(sid, band='23MHz'):
    return f'{sid}_13h_2025-04-01T01_{band}'


def ledger(d, rows):
    """The new search's gate ledger of 13h 23 MHz I: [(cand_id, ra, dec, veto, size role)]."""
    W.write_csv(f'{d}/jobs/13h_23MHz_I/v_deep_ledger.csv', W.LED_COLS,
                [dict(W.led_row(veto, role=role, ra=ra, dec=dec), date=c.split('_')[2]) for c, ra, dec, veto, role in rows])


def world(name, served, kept, shown, multi=(), new_multi=(), more=(), snr=None, other=(), **records):
    """A served I page {source: [cand_id]} (and multiples page ``multi``) and a new version whose catalog keeps ``kept`` and whose
    page shows ``shown`` {source: [cand_id]} (its multiples page ``new_multi``): (d, new run). ``more``: more new rows.
    ``other``: SRC's 32 MHz detections, on the served main and multiples pages and on the new main page."""
    d, at = W.fresh(name), {c: 120.0 + 0.5 * i for i, c in enumerate((*C, TWIN, C32))}
    row = {c: W.mc_row(c, at[c], 10.0, snr=(snr or {}).get(c, '8.0')) for c in at}
    on32 = {(I, '32MHz', SRC): list(other)} if other else {}
    q32 = [page(SRC, '32MHz')] if other else []
    base = W.mc_row(KEEP, 100.0, 30.0)
    W.make_run(f'{d}/Run_SLSTB', [base] + [row[c] for v in (*served.values(), other) for c in v],
               {(I, '23MHz', 'J0640+3000'): [KEEP], **{(I, '23MHz', s): v for s, v in served.items()},
                **{(IM, '23MHz', s): served[s] for s in multi}, **on32, **{(IM, *k[1:]): v for k, v in on32.items()}},
               {QI: [page(s) for s in ('J0640+3000', *served)] + q32, QM: [page(s) for s in multi] + q32})
    N = W.make_run(f'{d}/new', [base] + [row[c] for c in (*kept, *other)] + list(more),
                   {(I, '23MHz', 'J0640+3000'): [KEEP], **{(I, '23MHz', s): v for s, v in shown.items()},
                    **{(IM, '23MHz', s): v for s, v in dict(new_multi).items()}, **on32},
                   {QI: [page(s) for s in ('J0640+3000', *shown)] + q32, QM: [page(s) for s in dict(new_multi)]})
    W.builder(N, shown=[KEEP, *other] + [c for v in shown.values() for c in v], **records)
    return d, N


def assess(d, N, entries=(), rec='make', checked=None):
    """TR.assess of the world with its own pinned record (``rec`` 'make'; a dict: that record; None: none pinned)."""
    U = f'{d}/Run_SLSTB'

    def run(ent):
        with W.patch((SR, 'deep_root', lambda: d), (SR, '_config_dir', lambda: d), (CFG.serve, 'SUBLST_REMOVALS_RECORD', ent)):
            return TR.assess(U, U, N, entries, checked=checked or CHK, radius=W.RAD, evidence=W.evidence(d))
    if rec is None:
        return run(None)
    p = f'{d}/record.json'
    if rec == 'make':
        if os.path.exists(p):
            os.remove(p)
        PL.write_record(run(None), p, 'now')
    else:
        W.write(p, json.dumps(rec))
    return run(('record.json', hashlib.sha256(open(p, 'rb').read()).hexdigest()))


def entries(*keys, ruling=RO):
    return tuple(('SLSTB', k, ruling) for k in keys)


def left(a):
    """{key: [kinds]} of the sources the rule refuses; and the keys that no approval covers."""
    r, s, q = SR.unapproved(a['result'], a['approved'])
    return {k: [x for x, _t in v] for k, v in a['page_losses']['refused'].items()}, set(r) | {x['key'] for x in s + q}


SRC = 'J0800+1000'
KEY, MKEY = f'I/23MHz:{SRC}', f'I_multi/23MHz:{SRC}'
STACKED = dict(stack=[(C[0], '7.2', 1.1), (C[1], '7.1', 1.05)])


def test_causes():
    # the three tests, each with its record: passes; its values on the other side, or no record: refuses by name
    for test, ok, bad in (
            (STACK, dict(stack=[(C[0], '7.2', 1.1)]), [dict(stack=[(C[0], '7.8', 1.1)]), {}]),
            (SIZE, dict(size=[(C[0], '7.6', 'size 1.9 > 1.7')]), [dict(size=[(C[0], '8.4', 'size 1.9 > 1.7')])]),
            (BELOW, dict(below=[(C[0], '6.9')]), [])):
        a = assess(*world('cause', {SRC: C[:1]}, C[:1], {}, **ok))
        assert left(a) == ({}, set()) and a['approved'][KEY] == PL.PAGE_LOSS and not a['failures'], (test, left(a))
        assert a['page_losses']['counts']['I']['causes'] == {test: 1}, a['page_losses']['counts']
        for k in bad:
            a = assess(*world('cause', {SRC: C[:1]}, C[:1], {}, **k))
            assert left(a) == ({KEY: ['cause']}, {KEY}), (test, k, left(a))
            assert any(x.startswith(f'    {KEY}: {C[0]}: ') for x in a['lines']), a['lines']
    # the limits of the search: the row needs its own approval, the source has it by the rule
    limits = (('envelope', 'gaussfit-size', 'gate:envelope', []), ('row_line', 'row-line', '', []),
              ('measurement', 'reject_local_snr', '', ['cause']), ('search_veto', 'some_other', '', ['cause']))
    for rule, veto, role, kinds in limits:
        d, N = world('limit', {SRC: C[:1]}, [], {})
        ledger(d, [(C[0], 120.0, 10.0, veto, role)])
        a = assess(d, N, entries(C[0]))
        assert a['reasons'][C[0]][0] == rule and left(a) == (({KEY: kinds}, {KEY}) if kinds else ({}, set())), (rule, left(a))
        assert left(assess(d, N))[1] == ({C[0], KEY} if kinds else {C[0]}), (rule, 'the row is not approved by the rule')
    for rule, name, kinds in (('elevation', TR.ELEVATION_FILES[0], []), ('conformance', TR.REJECTED, ['cause'])):
        d, N = world('limit', {SRC: C[:1]}, [], {})
        row = dict(W.mc_row(C[0], 120.0, 10.0), window_elevation_deg='24.9', veto='x', cell='13h_23MHz', subband='23MHz',
                   ra_deg=120.0, dec_deg=10.0, detail='')
        W.write_csv(f'{d}/lst_13h/{name}', list(row), [row])
        a = assess(d, N, entries(C[0]))
        assert a['reasons'][C[0]][0] == rule and left(a)[0] == ({KEY: kinds} if kinds else {}), (rule, a['reasons'], left(a))
    d, N = world('limit', {SRC: C[:1]}, [], {})
    ledger(d, [])
    W.write_csv(f'{d}/jobs/13h_23MHz_I/refusals/13h_23MHz{TR.SEARCHTIER}', [], [('13h', '23MHz', C[0].split('_')[2], 'I', 3, 2, 'x', 'u')],
                header=False)
    a = assess(d, N, entries(C[0]))
    assert a['reasons'][C[0]][0] == 'search_tier' and left(a) == ({}, set()), (a['reasons'], left(a))


def test_every_detection():
    """One detection of two under a test, the other for a cause the rule does not cover: refused, unless that one is approved by
    name for its own cause."""
    d, N = world('every', {SRC: C[:2]}, C[1:2], {}, stack=[(C[1], '7.1', 1.05)])
    ledger(d, [(C[0], 120.0, 10.0, 'reject_local_snr', '')])
    a = assess(d, N, entries(C[0]))
    assert left(a) == ({KEY: ['cause']}, {KEY}), left(a)
    assert a['page_losses']['counts']['I']['causes'] == {PL.MANY: 1}
    a = assess(d, N, (('SLSTB', C[0], 'R-TEST-NAMED', 'measurement/reject_local_snr'),))
    assert left(a) == ({}, set()) and a['approved'][C[0]] == 'R-TEST-NAMED' and not a['failures'], left(a)
    a = assess(d, N, (('SLSTB', C[0], 'R-TEST-NAMED', 'envelope'),))            # approved for another cause: not named
    assert left(a)[0] == {KEY: ['cause']} and a['failures'], (left(a), a['failures'])


def test_labels():
    for journal in ('I', 'I_multi', 'fpsample_I_20261022'):
        for verdict, kinds in (('real', ['label']), ('probably-real', ['label']), ('lean-real', ['label']), ('FP', [])):
            d, N = world('label', {SRC: C[:2]}, C[:2], {}, **STACKED)
            W.label(f'{d}/Run_SLSTB', journal, SRC, verdict)
            a = assess(d, N)
            assert left(a) == (({KEY: kinds}, {KEY}) if kinds else ({}, set())), (journal, verdict, left(a))
            line = [x for x in a['lines'] if x.startswith(f'    Stokes I {SRC} [{verdict} (judgements_{journal})]: DISAPPEARS')]
            assert len(line) == 1 and all(c in line[0] for c in C[:2]), a['lines']
    # stored under an older name of the row: it counts at its stored position; one given later on the row itself replaces it
    older, U = 'J0759+1001', f'{d}/Run_SLSTB'
    for journal in ('I', 'I_multi', 'fpsample_I_20261022'):
        d, N = world('label', {SRC: C[:2]}, C[:2], {}, **STACKED)
        W.label(U, journal, older, 'real', at=(120.0, 10.0))
        a = assess(d, N)
        assert left(a) == ({KEY: ['label']}, {KEY}), (journal, left(a))
        assert any(x.startswith(f'    Stokes I {SRC} [real (judgements_{journal}, stored as {older})]: DISAPPEARS')
                   for x in a['lines']), a['lines']
        W.label(U, journal, SRC, 'FP')
        assert left(assess(d, N)) == ({}, set()), journal
        W.label(U, journal, older, 'lean-real', at=(120.0, 10.0))
        assert left(assess(d, N)) == ({KEY: ['label']}, {KEY}), journal
    # ... it counts for each of two rows it may belong to; one far from every row for none, and is named
    d, N = world('label', {SRC: C[:2], 'J0802+1000': C[2:3]}, C[:3], {'J0802+1000': C[2:3]}, **STACKED)
    rows = [W.surv_row(s, '23MHz', (C[0],), {}) for s in ('J0640+3000', SRC, 'J0802+1000')]
    W.write_csv(f'{U}/{I}/23MHz_sources_survivors.csv', W.SURV, [*rows[:2], dict(rows[2], ra=120.02)])
    W.label(U, 'I', older, 'real', at=(120.01, 10.0))
    a = assess(d, N)
    assert left(a) == ({KEY: ['label']}, {KEY}) and set(a['page_losses']['losses'].labels) == {('I', SRC), ('I', 'J0802+1000')}, a
    W.label(U, 'I', older, '', action='retract')
    W.label(U, 'I', older, 'real', at=(130.0, 10.0))
    W.label(U, 'I', 'J0900+1001', 'FP', at=(135.0, 10.0))
    a = assess(d, N)
    assert left(a) == ({}, set()) and any('(not compared): 2, 1 of them real, probably-real or lean-real; Stokes I '
                                          f'{older} (real, judgements_I; no page row near)' in x for x in a['lines']), a['lines']
    d, N = world('label', {SRC: C[:2]}, C[:2], {}, **STACKED)
    W.label(f'{d}/Run_SLSTB', journal, SRC, 'real')                  # retracted: no label
    W.label(f'{d}/Run_SLSTB', journal, SRC, '', action='retract')
    assert left(assess(d, N)) == ({}, set())
    # a multiples page's row with a real-type label must not leave the multiples page either, though the main page shows one left
    for verdict, new_multi, kinds in (('real', {}, ['label']), ('FP', {}, []), ('real', {'J0802+1000': C[1:3]}, [])):
        d, N = world('label', {SRC: C[:3]}, C[:3], {'J0802+1000': C[1:3] if new_multi else C[1:2]}, multi=(SRC,), new_multi=new_multi,
                     stack=[(C[0], '7.1', 1.1)] + ([] if new_multi else [(C[2], '7.1', 1.1)]))
        W.label(f'{d}/Run_SLSTB', 'I_multi', SRC, verdict)
        a = assess(d, N)
        assert left(a) == (({MKEY: kinds}, {MKEY}) if kinds else ({}, set())), (verdict, new_multi, left(a))
        n = [x for x in a['lines'] if x.startswith('  labeled rows of the multiples pages that leave them')]
        assert len(n) == 1 and (f': 1; Stokes I {SRC} ({verdict}, on the main page)' in n[0]) != bool(new_multi), n
    # a labeled row that stays and loses one of two detections: passes and is named with it
    d, N = world('label', {SRC: C[:2]}, C[:2], {'J0802+1000': C[1:2]}, stack=STACKED['stack'][:1])
    W.label(f'{d}/Run_SLSTB', 'I', SRC, 'real')
    a = assess(d, N)
    assert left(a) == ({}, set()), left(a)
    line = [x for x in a['lines'] if x.startswith(f'    Stokes I {SRC} [real (judgements_I)]: stays, 1 of its 2 detections on J0802')]
    assert len(line) == 1 and C[0] in line[0] and C[1] not in line[0] and STACK in line[0], a['lines']
    assert PL.switch_record(a['page_losses'])['labeled'] == {f'I {SRC}': dict(labels=['real'], left=[C[0]], disappears=False)}


def test_record():
    d, N = world('record', {SRC: C[:2]}, C[:2], {}, **STACKED)
    whole = assess(d, N)
    assert left(whole) == ({}, set()) and whole['page_losses']['differences'] == []
    rec = json.load(open(f'{d}/record.json'))
    a = assess(d, N, rec=None)
    assert left(a)[1] == {KEY} and 'no record is pinned' in ' '.join(a['lines']) and 'approves NOTHING' in ' '.join(a['lines'])

    def other(**k):
        return {**rec, **k}
    for r, words in ((other(served={**rec['served'], 'I': 'x'}), 'the served Stokes I'),
                     (other(new={'13h I': [3, 'x']}), 'the new catalog of 13h I'),
                     (other(new={**rec['new'], '14h I': [1, 'x']}), 'the new catalog of 14h I'),
                     (other(new={}), 'the new catalog of 13h I')):
        a = assess(d, N, rec=r)
        assert left(a)[1] == {KEY} and any(words in x for x in a['page_losses']['differences']), (words, a['page_losses'])
    # one S/N, one row more on a counted night, one served source: not the versions counted
    for change in ('snr', 'row', 'served'):
        shutil.copytree(d, f'{d}_{change}')
        e, M = f'{d}_{change}', f'{d}_{change}/new'
        if change == 'served':
            W.write_csv(f'{e}/Run_SLSTB/{IM}/23MHz_sources_survivors.csv', W.SURV, [W.surv_row(SRC, '23MHz', (), {})])
            W.write_csv(f'{e}/Run_SLSTB/{IM}/23MHz_source_members.csv', ['source_id', 'band', 'cand_id'], [(SRC, '23MHz', C[0])])
        else:
            rows = list(csv.DictReader(open(f'{M}/master_catalog.csv')))
            rows = [dict(r, snr='8.1') if r['cand_id'] == C[0] and change == 'snr' else r for r in rows]
            rows += [W.mc_row(C[0][:-1] + '7', 140.0, 10.0)] if change == 'row' else []
            W.write_csv(f'{M}/master_catalog.csv', W.MC_COLS, rows)
        a = assess(e, M, rec=rec)
        assert KEY in left(a)[1] and len(a['page_losses']['differences']) == 1, (change, a['page_losses']['differences'])
    # a night appended since the counts changes nothing and is named
    d, N = world('record', {SRC: C[:2]}, C[:2], {}, more=[W.mc_row('I1_13h_2026-12-07T01_23MHz_0001', 140.0, 10.0)], **STACKED)
    a = assess(d, N, rec=rec)
    assert left(a) == ({}, set()) and any('13h, 1 nights appended since (2026-12-07 1 rows)' in x for x in a['lines']), a['lines']
    # a record made of this version holds that night too
    PL.write_record(a, f'{d}/later.json', 'now')
    later = json.load(open(f'{d}/later.json'))
    assert later['nights']['13h'][-1] == '2026-12-07' and later['new']['13h I'][0] == rec['new']['13h I'][0] + 1, later
    # a record changed without its pin refuses
    p = f'{d}/record.json'
    with W.patch((SR, '_config_dir', lambda: d), (CFG.serve, 'SUBLST_REMOVALS_RECORD', ('record.json', 'f' * 64))):
        assert 'changed without its pin' in W.refuses(PL.pinned)
    with W.patch((SR, '_config_dir', lambda: d), (CFG.serve, 'SUBLST_REMOVALS_RECORD', ('absent.json', 'f' * 64))):
        assert 'unreadable' in W.refuses(PL.pinned)
    try:
        PL.write_record(whole, p, 'now')
        raise AssertionError('a record was written over')
    except FileExistsError:
        pass


def test_multiples():
    def one(name, kept, shown, new_multi=(), had=C[:3], **k):
        a = assess(*world(name, {SRC: had}, kept, shown, multi=(SRC,), new_multi=new_multi, **k))
        got = left(a)
        assert not a['failures'], a['failures']
        return got[0].get(MKEY, []), MKEY in got[1]
    three = [(c, '7.1', 1.1) for c in C[:3]]
    a = 'J0800+1001'
    assert one('m0', C[:3], {}, stack=three) == ([], False)                                    # all three removed by a test
    r = assess(*world('m0', {SRC: C[:3]}, C[:3], {}, multi=(SRC,), stack=three))
    assert r['one_left']['refused'] == [], r['one_left']            # not named again under the rule for one detection left
    assert one('m1', C[:3], {a: C[2:3]}, stack=three[:2]) == ([], False)                       # one left, on the main page
    assert one('m2', C[:3], {a: C[1:3]}, new_multi={a: C[1:3]}, stack=three[:1]) == ([], False)   # two left, still a multiple
    assert one('m3', C[:3], {a: C[1:3]}, stack=three[:1]) == (['count'], True)                 # two left, the page drops it
    # fits of one image are one time (Gregg 2026-09-05), no multiple: what a test left; a whole source that lost nothing. Refused:
    # its name has another window in another band; a detection left without a record; the two fits are in two sources
    two = [C[0], TWIN]
    three_ = dict(kept=[*two, C[1]], shown={a: two}, had=[*two, C[1]])
    assert one('f1', stack=three[1:2], **three_) == ([], False)
    assert one('f2', two, {a: two}, had=two) == ([], False)
    assert one('f3', two, {a: two}, had=two, other=[C32]) == (['follows'], True)
    assert one('f4', **three_) == (['cause'], True)
    assert one('f5', two, {a: two[:1], 'J0802+1000': two[1:]}, had=two) == (['split'], True)
    assert one('m4', C[:3], {a: C[:1], 'J0802+1000': C[1:3]}) == (['split'], True)             # all three shown, apart
    assert one('m5', C[:3], {a: C[1:2], 'J0802+1000': C[2:3]}, stack=three[:1]) == (['split'], True)
    # ... two of the three on the new multiples page; all three, under two names (not lost); the two that a test left, under two
    # names; one of these two on the main page only; both, and a third whose removal has no record
    b = 'J0802+1000'
    assert one('m9', C[:3], {a: C[:1], b: C[1:3]}, new_multi={b: C[1:3]}) == (['split'], True)
    assert one('m10', C[:3], {a: C[:1], b: C[1:3]}, new_multi={a: C[:1], b: C[1:3]}) == ([], False)
    assert one('m11', C[:3], {a: C[1:2], b: C[2:3]}, new_multi={a: C[1:2], b: C[2:3]}, stack=three[:1]) == ([], False)
    assert one('m12', C[:3], {a: C[1:2], b: C[2:3]}, new_multi={a: C[1:2]}, stack=three[:1]) == (['split'], True)
    assert one('m13', C[:3], {a: C[1:2], b: C[2:3]}, new_multi={a: C[1:2], b: C[2:3]}) == (['cause'], True)
    assert one('m6', C[:3], {a: C[2:3]}, stack=three[:1]) == (['cause'], True)                 # one without a record
    d, N = world('m7', {SRC: C[:1]}, C[:1], {a: C[:1]}, multi=(SRC,))                          # shown, no longer a multiple
    r = assess(d, N)
    assert left(r) == ({MKEY: ['follows']}, {MKEY}), left(r)
    d, N = world('m8', {SRC: C[:3]}, C[:3], {a: C[:1], 'J0802+1000': C[1:3]}, multi=(SRC,))
    text = '\n'.join(assess(d, N)['lines'])
    assert 'GROUPING LOSS: two or more of its detections are on the main page in different sources, no longer joined: 1 (I_multi 1)' \
        in text and f'{MKEY}: {a} ({C[0]}); J0802+1000 ({C[1]}, {C[2]})' in text, text


def test_counts():
    served = {SRC: C[:2], 'J0810+1000': C[2:5], 'J0812+1000': C[5:6]}
    stack = [(c, '7.1', 1.1) for c in (C[0], C[1], C[2])]
    d, N = world('counts', served, C[:6], {'J0811+1000': C[3:5]}, stack=stack, below=[(C[5], '6.8')])
    a = assess(d, N)
    p = a['page_losses']
    assert left(a) == ({}, set()) and p['counts']['I'] == {'disappear': 2, 'fewer': 1, 'detections': 4, 'causes': {
        STACK: 1, BELOW: 1}, 'detection_causes': {STACK: 3, BELOW: 1}}, (left(a), p['counts'])
    assert p['rows'] == {'I': {SRC: STACK, 'J0812+1000': BELOW}, 'V': {}}, p['rows']
    assert any('the same rows, each by the same cause' in x for x in a['lines']) and PL.switch_record(p)['rows_that_differ'] == {
        'I': [], 'V': []}
    assert any(x.startswith('  Stokes I: 2 page rows disappear, approved by the rule 2; 1 stay with fewer') for x in a['lines'])
    b = assess(d, N, entries(KEY))
    assert any('approved by named entries and earlier rules 1, the rule 1;' in x for x in b['lines']), b['lines']
    # the record held another list: a row more, a row less, another cause - each named, with its cause or where it is shown
    rec = json.load(open(f'{d}/record.json'))
    rec['rows'] = {'I': {'J0810+1000': STACK, 'J0812+1000': STACK}, 'V': {}}
    a = assess(d, N, rec=rec)
    assert PL.switch_record(a['page_losses'])['rows_that_differ']['I'] == [SRC, 'J0810+1000', 'J0812+1000']
    x = [y for y in a['lines'] if y.startswith('    Stokes I J08') and '; in the record: ' in y]
    assert len(x) == 3 and 'disappears now' in x[0] and C[0] in x[0] and x[0].endswith('it does not disappear') and \
        'stays now: 2 of its 3 detections on J0811+1000' in x[1] and x[1].endswith(STACK) and BELOW in x[2], x


def test_source_entry_for_a_test():
    key = (('SLSTB', KEY, 'R-TEST-NAMED', BELOW),)
    d, N = world('entry', {SRC: C[:1]}, C[:1], {}, below=[(C[0], '6.9')])
    a = assess(d, N, key, rec=None)                                     # approved by name: the record plays no part
    assert left(a)[1] == set() and not a['failures'] and a['approved'][KEY] == 'R-TEST-NAMED', (left(a), a['failures'])
    for name, kept, rec in (('another test', C[:1], dict(stack=[(C[0], '7.2', 1.1)])), ('no record', C[:1], {}), ('gone', [], {})):
        d, N = world('entry', {SRC: C[:1]}, kept, {}, **rec)
        a = assess(d, N, key, rec=None)
        assert len(a['failures']) == 1 and f'REASON NOT {BELOW!r}' in a['failures'][0] and C[0] in a['failures'][0], (name, a['failures'])
    # the named test, with values that do not remove the detection; and a source that lost another detection from the catalog too
    d, N = world('entry', {SRC: C[:1]}, C[:1], {}, stack=[(C[0], '7.8', 1.1)])
    a = assess(d, N, (('SLSTB', KEY, 'R-TEST-NAMED', STACK),), rec=None)
    assert len(a['failures']) == 1 and f'REASON NOT {STACK!r}' in a['failures'][0], a['failures']
    d, N = world('entry', {SRC: C[:2]}, C[1:2], {}, below=[(C[1], '6.9')])
    ledger(d, [(C[0], 120.0, 10.0, 'row-line', '')])
    a = assess(d, N, key + entries(C[0]), rec=None)
    assert len(a['failures']) == 1 and f'{C[0]}: no longer in the catalog' in a['failures'][0] and C[1] not in a['failures'][0], a['failures']
    # a row's entry cannot name a test of the builder: its row was removed by none
    d, N = world('entry', {SRC: C[:1]}, [], {})
    ledger(d, [(C[0], 120.0, 10.0, 'row-line', '')])
    a = assess(d, N, (('SLSTB', C[0], 'R-TEST-NAMED', BELOW),), rec=None)
    assert any(f'approval {C[0]} ' in x and 'REASON NOT' in x for x in a['failures']), a['failures']


def test_gate():
    """The seal check itself passes on the rule's approvals and leaves the counts for the switch's record."""
    d, N = world('gate', {SRC: C[:2]}, C[:2], {}, **STACKED)
    assess(d, N)
    ent = ('record.json', hashlib.sha256(open(f'{d}/record.json', 'rb').read()).hexdigest())
    U = f'{d}/Run_SLSTB'
    for pin, ok in ((ent, True), (None, False)):
        with W.patch((SR, 'deep_root', lambda: d), (SR, '_config_dir', lambda: d), (CFG.serve, 'SUBLST_REMOVALS_RECORD', pin)):
            g = TR.gate(U, U, (), checked=CHK, radius=W.RAD, evidence=W.evidence(d))
            out = W.refuses(g, N)
        assert (out is None) == ok, out
        assert not ok or g.page_losses['approved'] == {'I': 1} and g.page_losses['counts']['I']['disappear'] == 1, g.page_losses


def test_committed():
    S = CFG.serve
    assert {'SUBLST_REMOVALS_FILES', 'SUBLST_REMOVALS_REASON_CHECKED', 'SUBLST_REMOVALS_RECORD'} <= set(S.PROTECTED_KEYS)
    got = {e[1]: (e[2], e[3]) for e in SR.file_entries(S.SUBLST_REMOVALS_FILES)}
    consistent, parent = 'R-PULSAR-SOURCE-CONSISTENCY-KEEP-REAL-REMOVE-BACKGROUND', 'R-PULSAR-TABLE-EXEMPTION-PULSAR-MUST-BE-THE-PARENT'
    assert got == {**{k: (PL.RULING, BELOW) for k in ('V/55MHz:J1906+1835', 'V/78MHz:J1434-2358', 'V/59MHz:J0400+7151')},
                   **{k: (consistent, 'conformance') for k in ('I1_15h_2025-04-12T00_Red_0865', 'I1_15h_2025-04-14T02_Red_3016',
                                                               'I/Red:J1303+3824', 'I_multi/Red:J1303+3824',
                                                               'I1_15h_2025-05-07T02_23MHz_2801', 'I1_23h_2025-08-26T04_Red_2222',
                                                               'I1_23h_2025-09-01T02_27MHz_1692')},
                   **{k: (parent, 'conformance') for k in ('I1_14h_2025-05-05T00_27MHz_1491', 'I/27MHz:J0858+3344',
                                                           'I1_16h_2025-04-12T01_23MHz_0495', 'I1_21h_2025-09-03T04_Red_8895')}}, got
    assert S.SUBLST_REMOVALS_REASON_CHECKED == {r: SR.PER_ENTRY for r in (PL.RULING, consistent, parent)}
    chk = TR.reason_checked()
    assert set(chk) == set(CFG.catalog_conform.APPROVALS_REASON_CHECKED_TENMIN) | set(S.SUBLST_REMOVALS_REASON_CHECKED)
    r = next(k for k, v in CFG.catalog_conform.APPROVALS_REASON_CHECKED_TENMIN.items() if v == SR.PER_ENTRY)
    with W.patch((S, 'SUBLST_REMOVALS_REASON_CHECKED', {r: SR.PER_ENTRY})):         # in both maps by one cause: one check
        assert TR.reason_checked() == CFG.catalog_conform.APPROVALS_REASON_CHECKED_TENMIN
    with W.patch((S, 'SUBLST_REMOVALS_REASON_CHECKED', {r: 'envelope'})):
        assert 'one ruling, one check' in W.refuses(TR.reason_checked)
    assert set(got) <= {e[1] for e in SR.entries()} and not set(got) & {e[1] for e in SR.entries(CFG.catalog_conform)}
    # the record: the counts of 2026-12-24 (412 Stokes I and 199 Stokes V page rows disappear), 24 LSTs in both Stokes
    rec, name = PL.pinned()
    assert name and rec['ruling'] == PL.RULING and set(rec['new']) == {f'{h:02d}h {s}' for h in range(24) for s in 'IV'}, name
    assert {s: rec['counts'][s]['disappear'] for s in 'IV'} == {'I': 412, 'V': 199} == {s: len(rec['rows'][s]) for s in 'IV'}
    assert set(rec['nights']) == {f'{h:02d}h' for h in range(24)} and max(n for v in rec['nights'].values() for n in v) < '2026-12-07'


def main():
    tests = [test_causes, test_every_detection, test_labels, test_record, test_multiples, test_counts, test_source_entry_for_a_test,
             test_gate, test_committed]
    assert {t.__name__ for t in tests} == {n for n in globals() if n.startswith('test_')}, 'a test is not listed'
    tests = [t for t in tests if not sys.argv[1:] or t.__name__ in sys.argv[1:]]
    fails = 0
    for t in tests:
        try:
            t()
            print(f'PASS {t.__name__}')
        except Exception as e:          # noqa: BLE001 - every test runs; the failures are counted
            fails += 1
            print(f'FAIL {t.__name__}: {type(e).__name__}: {str(e)[:2000]}')
    shutil.rmtree(TMP, ignore_errors=True)
    print(f'{len(tests) - fails} of {len(tests)} passed')
    return 1 if fails else 0


if __name__ == '__main__':
    sys.exit(main())
