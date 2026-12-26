"""The page losses the 10-minute switch's gate approves by rule (lib/serve/tenmin_page_losses.py; Gregg 2026-12-25, answer 5):

  1. a lost source passes when every detection it lost has a named test or limit (each of the three single-detection tests and
     of the four limits), and refuses by name for any other cause, a test without its record, or values on the wrong side;
  2. a page row with a real-type label must not disappear (each journal; a label stored under an older name of the row counts
     too); one that stays, or a row labeled otherwise, passes and is named with every detection it loses;
  3. only what the pinned record lists is approved: another name or cause refuses; a page row that disappears or loses more than
     listed refuses the switch, also where no source is lost; another served version, or no record, and the rule approves
     nothing; a new catalog that differs is named; nights appended since change nothing; a changed record file refuses;
     at a later switch the list does not apply: every lost catalog row and source needs its own approval;
  4. the multiples pages: what the rule approves, how each of these leaves (its class in the record), and the losses made by
     the grouping, refused by kind; the main page's queue must name what is left;
  5. what answer 5 does not cover (question 6) waits: refused until the ID of Gregg's ruling stands in the list;
  6. the counts per Stokes and cause, and each page row that differs from the record named with its cause or where it is shown;
  7. a source's entry for the builder's test: approved for that test alone;
  8. the committed entries, rulings and record.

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


def assess(d, N, entries=(), rec='make', checked=None, six='R-GREGG-TEST-6'):
    """TR.assess of the world with its own pinned record (``rec`` 'make': with the ruling ``six`` on question 6; a dict: that
    record; None: none pinned)."""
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
        rec = json.load(open(p))
        assert rec['waits'] == PL.WAITS and PL.answered(rec) == '', rec['waits']               # a new record waits
        rec['waits']['ruling'] = six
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
    assert left(a) == ({}, set()) and any('position name one: 2, 1 of them real, probably-real or lean-real; Stokes I '
                                          f'{older} (real, judgements_I; no page row near)' in x for x in a['lines']), a['lines']
    # ... a real-type one refuses the switch when a page row within one beam loses a detection: it may be that row's
    for verdict, dec, stack, n in (('real', 10.2, STACKED['stack'], 1), ('lean-real', 9.8, STACKED['stack'], 1),
                                   ('uncertain', 10.2, STACKED['stack'], 0), ('real', 10.6, STACKED['stack'], 0),
                                   ('real', 10.2, [], 0)):
        d, N = world('label', {SRC: C[:2]}, C[:2], {} if stack else {SRC: C[:2]}, stack=stack)
        W.label(f'{d}/Run_SLSTB', 'I', older, verdict, at=(120.0, dec))
        a = assess(d, N)
        b = a['page_losses']['beyond']
        assert len(b) == n and left(a) == ({}, set()), (verdict, dec, b, left(a))
        assert not n or f'label {verdict} (judgements_I), stored as {older}, finds no page row; {SRC}, 12.0' in \
            b[0].replace('11.99', '12.0').replace('12.00', '12.0') and C[0] in b[0], b
    # ... unless an earlier version shows on which detections it was given: it is the label of the row that holds them now, 3 deg
    # from its stored position
    for before, reason in ((True, ['label']), (False, None)):
        d, N = world('label', {SRC: C[:2]}, C[:2], {}, **STACKED)
        W.label(f'{d}/Run_SLSTB', 'I', 'J0800+1300', 'real', at=(120.0, 13.0))
        if before:
            rows = [W.mc_row(C[5], 120.0, 13.0)] + [W.mc_row(c, 120.0 + 0.5 * i, 10.0) for i, c in enumerate(C[:2])]
            W.make_run(f'{d}/Run_SLSTB.prev_20261116T000000', rows, {(I, '23MHz', 'J0800+1300'): [C[5], *C[:2]]}, {})
        assert left(assess(d, N))[0].get(KEY) == reason, (before, left(assess(d, N)))
    # ... and also when that row is on the multiples page alone and leaves it
    d, N = world('label', {SRC: C[:2]}, C[:2], {'J0802+1000': C[:2]}, multi=(SRC,))
    W.label(f'{d}/Run_SLSTB', 'I_multi', older, 'real', at=(120.0, 10.2))
    assert len(assess(d, N)['page_losses']['beyond']) == 1
    # ... or stays there and loses one of three (the main page has them on a row of another name, 5 deg away)
    d, N = world('label', {SRC: C[:3]}, C[:3], {'J0820+1000': C[1:3]}, multi=(SRC,), new_multi={'J0820+1000': C[1:3]},
                 stack=STACKED['stack'][:1])
    for f in ('sources_survivors', 'source_members'):
        p = f'{d}/Run_SLSTB/{I}/23MHz_{f}.csv'
        rows = [dict(r, source_id='J0820+1000', **({'ra': 125.0, 'identity_id': 'J0820+1000'} if 'ra' in r else {}))
                if r['source_id'] == SRC else r
                for r in csv.DictReader(open(p))]
        W.write_csv(p, list(rows[0]), rows)
    W.label(f'{d}/Run_SLSTB', 'I_multi', older, 'real', at=(120.0, 10.2))
    a = assess(d, N)
    ls, b = a['page_losses']['losses'], a['page_losses']['beyond']
    assert set(ls.rows) == {('I', 'J0820+1000')} and not ls.off_multiples and len(b) == 1 and f'no page row; {SRC}, ' in b[0], b
    # ... and also when that row is not the nearest one: each within one beam counts, one beyond it does not
    for dec, hit in ((10.3, True), (10.6, False)):
        d, N = world('label', {SRC: C[:2], 'J0802+1000': C[2:3]}, C[:3], {'J0802+1000': C[2:3]}, **STACKED)
        p = f'{d}/Run_SLSTB/{I}/23MHz_sources_survivors.csv'
        rows = [dict(r, ra=120.0, dec=dec if r['source_id'] == SRC else 9.95) if r['source_id'] != 'J0640+3000' else r
                for r in csv.DictReader(open(p))]
        W.write_csv(p, list(rows[0]), rows)
        W.label(f'{d}/Run_SLSTB', 'I', older, 'real', at=(120.0, 10.1))
        a = assess(d, N, rec=None)                                       # at any switch: here no list applies
        near, b = a['page_losses']['losses'].unplaced[0][4], a['page_losses']['beyond']
        assert near['position_row'] == 'J0802+1000' and [x[3] for x in near['beside']] == ['J0802+1000', SRC][:1 + hit], near
        assert len(b) == hit and (not hit or f'no page row; {SRC}, 12.0' in b[0]), b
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
    for r, words, ok in ((other(served={**rec['served'], 'I': 'x'}), 'the served Stokes I', False),
                         (other(new={'13h I': [3, 'x']}), 'the new catalog of 13h I', True),
                         (other(new={**rec['new'], '14h I': [1, 'x']}), 'the new catalog of 14h I', True),
                         (other(new={}), 'the new catalog of 13h I', True)):
        a = assess(d, N, rec=r)
        assert left(a)[1] == (set() if ok else {KEY}) and any(words in x for x in a['page_losses']['differences']) \
            and a['page_losses']['beyond'] == [] and len(a['page_losses']['unlisted']) == (not ok), (words, a['page_losses'])
        assert any(words in x and ('approves NOTHING' in x) != ok for x in a['lines']), a['lines']
    # one S/N, one row more on a counted night: another new version, and the list still holds; one served source: another list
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
        assert (KEY in left(a)[1]) == (change == 'served') and len(a['page_losses']['differences']) == 1, (change, left(a))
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


def test_the_list():
    """Only the listed names and causes; every other loss refuses and is named, also of a row that stays."""
    a_, b_ = 'J0810+1000', 'J0812+1000'
    served = {SRC: C[:2], a_: C[2:5], b_: C[5:6]}
    stack = [(c, '7.1', 1.1) for c in C[:7]]
    build = [dict(shown={a_: C[3:5], b_: C[5:6]}, stack=stack[:3]),              # listed: SRC disappears, a_ loses one of three
             dict(shown={a_: C[3:5]}, stack=stack[:6]),                           # b_ disappears too
             dict(shown={a_: C[4:5], b_: C[5:6]}, stack=stack[:4]),               # a_ stays and loses another one
             dict(shown={a_: C[2:5], b_: C[5:6]}, stack=stack[:2]),               # a_ loses nothing: less than listed
             dict(shown={SRC: C[1:2], a_: C[3:5], b_: C[5:6]}, stack=[stack[0], stack[2]]),   # SRC stays
             dict(shown={a_: C[3:5], b_: C[5:6]}, stack=stack[1:3], size=[(C[0], '7.6', 'size 1.9 > 1.7')])]   # another cause
    d, N = world('list', served, C[:6], build[0]['shown'], stack=build[0]['stack'])
    a = assess(d, N)
    rec = json.load(open(f'{d}/record.json'))
    assert rec['rows'] == {'I': {SRC: STACK}, 'V': {}} and rec['multiples'] == {}, rec
    assert rec['lost'] == {'I': {SRC: {STACK: C[:2]}, a_: {STACK: C[2:3]}}, 'V': {}}, rec['lost']
    assert left(a) == ({}, set()) and a['page_losses']['beyond'] == [], a['page_losses']['beyond']
    ka, kb = f'I/23MHz:{a_}', f'I/23MHz:{b_}'
    for k, refused, named in ((1, {kb: ['list', 'list']}, {b_: C[5]}), (2, {}, {a_: C[3]}), (3, {}, {}), (4, {}, {}),
                              (5, {KEY: ['list', 'list']}, {SRC: C[0]})):
        d, N = world('list', served, C[:6], **build[k])
        a = assess(d, N, rec=rec)
        p = a['page_losses']
        got = left(a)
        assert {x: v for x, v in got[0].items() if x != ka} == refused and set(refused) <= got[1] <= {*refused, ka}, (k, got)
        assert len(p['beyond']) == len(named) and all(any(f'  Stokes I {n}: ' in x and c in x.split('not on the list: ')[1]
                                                          for x in p['beyond']) for n, c in named.items()), (k, p['beyond'])
        assert any(x == f'  BEYOND THE LIST, refused: {len(named)}' for x in a['lines']), a['lines']
        assert k != 2 or ': stays, 1 of its 3 detections on J0810+1000; not on the list: ' in p['beyond'][0] and C[2] not in \
            p['beyond'][0], p['beyond']
        # with an entry for each other lost source the switch refuses only what the row that stays loses beyond the list
        with W.patch((SR, 'deep_root', lambda: d), (SR, '_config_dir', lambda: d), (CFG.serve, 'SUBLST_REMOVALS_RECORD', (
                'record.json', hashlib.sha256(open(f'{d}/record.json', 'rb').read()).hexdigest()))):
            U = f'{d}/Run_SLSTB'
            ent = entries(*(x['key'] for x in a['result']['sources'] if x['key'] != ka))
            out = W.refuses(TR.gate(U, U, ent, checked=CHK, radius=W.RAD, evidence=W.evidence(d)), N)
            say = TR.describe(U, U, N, ent, checked=CHK, radius=W.RAD, evidence=W.evidence(d))[0]
        assert (out is None) == (k != 2) == ('the switch passes' in say) and (out is None or p['beyond'][0] in out), (k, out, say)
    # a later switch: the list is not of what is served, and what a row loses that stays is named, not refused
    d, N = world('list', served, C[:6], **build[2])
    a = assess(d, N, entries(KEY), rec={**rec, 'served': {**rec['served'], 'V': 'x'}})
    assert a['page_losses']['beyond'] == [] and left(a)[0] == {} and len(a['page_losses']['unlisted']) == 1 \
        and f'Stokes I {a_}: stays, 1 of its 3' in a['page_losses']['unlisted'][0], a['page_losses']['unlisted']
    assert any('no list is of what is served: 1 page rows lose' in x for x in a['lines']), a['lines']
    # an approval of the detection itself: counted, though not on the list
    d, N = world('list', {SRC: C[:2]}, C[1:2], {SRC: C[1:2]})
    ledger(d, [(C[0], 120.0, 10.0, 'reject_local_snr', '')])
    for ent, n in (((), 1), (entries(C[0]), 0)):
        a = assess(d, N, ent, rec={**rec, 'lost': {'I': {}, 'V': {}}, 'rows': {'I': {}, 'V': {}}, 'served': PL.versions(
            *(lambda r: (r['page_losses']['losses'].served, r['served_rows'], r['new_rows']))(assess(d, N, rec=None)))['served']})
        assert len(a['page_losses']['beyond']) == n, (ent, a['page_losses']['beyond'])
    # one that two served sources hold: an approval of one of them does not cover the other
    d, N = world('list', {SRC: C[:2], b_: C[1:3]}, C[:3], {b_: C[2:3]}, **STACKED)
    a = assess(d, N, entries(KEY), rec={**json.loads(json.dumps(assess(d, N) and json.load(open(f'{d}/record.json')))),
                                        'lost': {'I': {}, 'V': {}}})
    b = a['page_losses']['beyond']
    assert len(b) == 2 and all(C[1] in x and C[0] not in x for x in b) and f'Stokes I {b_}: stays' in b[1], b
    # a lost detection of a listed row whose cause no test names is refused, though the list was made with it
    d, N = world('list', {SRC: C[:2]}, C[:2], {SRC: C[1:2]})
    a = assess(d, N)
    assert len(a['page_losses']['beyond']) == 1 and C[0] in a['page_losses']['beyond'][0], a['page_losses']['beyond']
    # a source of the multiples page: on the list by its name and class
    d, N = world('list', {SRC: C[:3]}, C[:3], {a_: C[2:3]}, multi=(SRC,), stack=stack[:2])
    a, rec = assess(d, N), json.load(open(f'{d}/record.json'))
    assert left(a) == ({}, set()) and rec['multiples'] == {MKEY: 'one window left'}, (left(a), rec['multiples'])
    assert left(assess(d, N, rec={**rec, 'multiples': {}})) == ({MKEY: ['list']}, {MKEY})
    # ... one that the list has shown on the new multiples page refuses when it is not; the other way round it passes
    for was in PL.LEAVES:
        a = assess(d, N, rec={**rec, 'multiples': {MKEY: was}})
        want = ({MKEY: ['list']}, {MKEY}) if was in ('other name', 'several names', 'same name') else ({}, set())
        assert left(a) == want, (was, left(a))
    d, N = world('list', {SRC: C[:3]}, C[:3], {a_: C[1:3]}, multi=(SRC,), new_multi={a_: C[1:3]}, stack=stack[:1])
    a = assess(d, N, rec={**(assess(d, N) and json.load(open(f'{d}/record.json'))), 'multiples': {MKEY: 'one window left'}})
    assert left(a) == ({}, set()), left(a)


def test_a_later_switch():
    """the list is of one served version: at a later switch every lost catalog row and every lost source needs its own approval;
    a page row that stays with fewer detections is named, and it is the approval of the row or the source that it waits for"""
    a_ = 'J0810+1000'
    d, N = world('later', {SRC: C[:1], a_: C[1:3]}, C[2:3], {a_: C[2:3]})                 # C[0] and C[1] leave the catalog
    ledger(d, [(C[0], 120.0, 10.0, 'gaussfit-size', 'gate:envelope'), (C[1], 120.5, 10.0, 'gaussfit-size', 'gate:envelope')])
    assess(d, N, entries(C[0], C[1]))
    rec = json.load(open(f'{d}/record.json'))
    later = {**rec, 'served': {**rec['served'], 'V': 'x'}}
    U = f'{d}/Run_SLSTB'
    for r, own in ((later, {KEY}), (rec, set())):                                          # rec: this switch, by its list
        for ent in ((), (C[0],), (C[1],), (C[0], C[1]), (C[0], C[1], KEY)):
            a = assess(d, N, entries(*ent), rec=r)
            need = ({C[0], C[1]} | own) - set(ent)
            assert left(a)[1] == need, (ent, left(a)[1], need)
            assert a['page_losses']['beyond'] == [] and (own or not a['page_losses']['unlisted']), a['page_losses']['unlisted']
            assert not own or C[1] in ent or any(f'Stokes I {a_}: stays, 1 of its 2' in x for x in a['page_losses']['unlisted'])
            with W.patch((SR, 'deep_root', lambda: d), (SR, '_config_dir', lambda: d), (CFG.serve, 'SUBLST_REMOVALS_RECORD', (
                    'record.json', hashlib.sha256(open(f'{d}/record.json', 'rb').read()).hexdigest()))):
                out = W.refuses(TR.gate(U, U, entries(*ent), checked=CHK, radius=W.RAD, evidence=W.evidence(d)), N)
            assert (out is None) == (not need) and all(c in out for c in need & {C[0], C[1]}), (ent, out)
    # a detection that a test took off the page is still in the catalog: the source that showed it is lost, and needs its approval
    d, N = world('later', {SRC: C[:1], a_: C[1:3]}, C[1:3], {a_: C[2:3]}, stack=[(C[1], '7.1', 1.1)])
    ledger(d, [(C[0], 120.0, 10.0, 'gaussfit-size', 'gate:envelope')])
    ka = f'I/23MHz:{a_}'
    for ent, need in (((C[0], KEY), {ka}), ((C[0], KEY, ka), set())):
        a = assess(d, N, entries(*ent), rec=None)
        named = a['page_losses']['unlisted']
        assert left(a)[1] == need and a['page_losses']['beyond'] == [] and len(named) == len(need) and all(
            f'Stokes I {a_}: stays, 1 of its 2' in x for x in named), (left(a), named)


def test_how_a_source_leaves_the_multiples_page():
    """the class that the record gives each source of a multiples page that the rule approves, and the report's count"""
    a_, b_, two = 'J0801+1000', 'J0803+1000', [C[0], TWIN]
    three = [(c, '7.1', 1.1) for c in C[:3]]
    for name, had, shown, new_multi, k in (
            ('row gone', C[:3], {}, {}, dict(stack=three)),
            ('band gone', C[:3], {}, {}, dict(stack=three, other=[C32])),
            ('one window left', C[:3], {a_: C[2:3]}, {}, dict(stack=three[:2])),
            ('one window left', C[:3], {SRC: C[2:3]}, {}, dict(stack=three[:2])),
            ('other name', C[:3], {a_: C[1:3]}, {a_: C[1:3]}, dict(stack=three[:1])),
            ('other name', C[:3], {a_: C[2:3]}, {a_: C[2:3]}, dict(stack=three[:2])),
            ('several names', C[:3], {SRC: C[1:2], b_: C[2:3]}, {SRC: C[1:2], b_: C[2:3]}, dict(stack=three[:1])),
            ('same name', C[:3], {SRC: C[1:3]}, {SRC: C[1:3]}, dict(stack=three[:1])),
            ('one image', two, {a_: two}, {}, {})):
        d, N = world('leaves', {SRC: had}, had, shown, multi=(SRC,), new_multi=new_multi, **k)
        a = assess(d, N)
        got = json.load(open(f'{d}/record.json'))['multiples']
        assert got == {MKEY: name} and left(a)[0].get(MKEY) is None, (name, got, left(a))
        assert any('sources of the multiples pages that leave them' in x and x.endswith(f': {PL.LEAVES[name]}: 1, 0')
                   for x in a['lines']), a['lines']
        # question 6: two of the classes wait for its answer, whatever else the source's page row does
        k = left(assess(d, N, six=PL.AWAITING))[0].get(MKEY)
        assert k == (['waits'] if name == 'band gone' else None), (name, k)
    # a detection of the main page's row that the multiples page did not have stays: neither the row nor the band is gone
    d, N = world('leaves', {SRC: C[:3]}, C[:3], {SRC: C[2:3]}, multi=(SRC,), stack=three[:2])
    p = f'{d}/Run_SLSTB/{IM}/23MHz_source_members.csv'
    rows = [r for r in csv.DictReader(open(p)) if r['cand_id'] != C[2]]
    W.write_csv(p, list(rows[0]), rows)
    assess(d, N)
    assert json.load(open(f'{d}/record.json'))['multiples'] == {MKEY: 'others in the band'}
    assert left(assess(d, N, six=PL.AWAITING)) == ({MKEY: ['waits'], KEY: ['waits']}, {MKEY, KEY})
    # ... nor when one of its detections was on a row of another name, which stays
    d, N = world('leaves', {SRC: C[:2], b_: C[2:4]}, C[:4], {b_: C[3:4]}, multi=(SRC,), stack=three)
    p = f'{d}/Run_SLSTB/{IM}/23MHz_source_members.csv'
    rows = list(csv.DictReader(open(p)))
    W.write_csv(p, list(rows[0]), rows + [dict(rows[0], cand_id=C[2])])
    assess(d, N)
    assert json.load(open(f'{d}/record.json'))['multiples'] == {MKEY: 'others in the band'}


def test_question_6():
    """A main-page row that stays with fewer detections, and a source of the multiples pages of which nothing is left while its
    row stays: refused until the ID of Gregg's ruling stands in the list; what is approved otherwise does not wait."""
    d, N = world('six', {SRC: C[:2]}, C[:2], {}, multi=(SRC,), other=[C32], **STACKED)          # SRC stays at 32 MHz
    own = entries(f'I_multi/32MHz:{SRC}')                                # its one detection there is on the multiples page no more
    U, text = f'{d}/Run_SLSTB', 'put to Gregg on 2026-12-25 (question 6), waits for the answer'
    assert PL.KINDS['waits'] == PL.WAITS['question'] == text

    def gate():
        with W.patch((SR, 'deep_root', lambda: d), (SR, '_config_dir', lambda: d), (CFG.serve, 'SUBLST_REMOVALS_RECORD', (
                'record.json', hashlib.sha256(open(f'{d}/record.json', 'rb').read()).hexdigest()))):
            return W.refuses(TR.gate(U, U, own, checked=CHK, radius=W.RAD, evidence=W.evidence(d)), N)
    for six in (PL.AWAITING, '', None, 'R-REFACTOR-20261225-X', ['R-GREGG-X']):
        a = assess(d, N, own, six=six)
        assert left(a) == ({KEY: ['waits'], MKEY: ['waits']}, {KEY, MKEY}) and a['page_losses']['approved'] == {}, (six, left(a))
        assert any(f'1 stay with fewer detections (1 of them with 2 detections that nothing else approves: {text}, the switch refuses)'
                   in x for x in a['lines']) and any(f'{PL.LEAVES["band gone"]} ({text}): 1, 0' in x for x in a['lines']), a['lines']
        assert f'NOT approved by the rule - {text}: 2 (I 1, I_multi 1)' in '\n'.join(a['lines']), a['lines']
        out = gate()
        assert KEY in out and MKEY in out and text in out, out
    rec = json.load(open(f'{d}/record.json'))
    del rec['waits']                                                     # a list that does not say it
    assert left(assess(d, N, own, rec=rec))[1] == {KEY, MKEY}
    # an entry for the source: it does not wait, and the row's count says so
    a = assess(d, N, own + entries(KEY), six=PL.AWAITING)
    assert left(a) == ({MKEY: ['waits']}, {MKEY}) and any('; 1 stay with fewer detections; 2 detections' in x for x in a['lines'])
    # answered: it passes, and the approval names that ruling too
    a = assess(d, N, own)
    assert left(a) == ({}, set()) and gate() is None and a['approved'][KEY] == a['approved'][MKEY] == \
        f'{PL.PAGE_LOSS}; question 6: R-GREGG-TEST-6' and text not in '\n'.join(a['lines']), (left(a), a['approved'])
    # a row that disappears is answer 5's: it waits for nothing
    d, N = world('six', {SRC: C[:2]}, C[:2], {}, multi=(SRC,), **STACKED)
    a = assess(d, N, six=PL.AWAITING)
    assert left(a) == ({}, set()) and a['approved'][KEY] == a['approved'][MKEY] == PL.PAGE_LOSS, left(a)
    # at a later switch no list applies, and nothing waits: each loss needs its own approval
    a = assess(d, N, rec=None)
    assert not a['page_losses']['waits'] and left(a)[1] == {KEY, MKEY} and text not in '\n'.join(a['lines']), left(a)


def test_no_cause():
    """a detection of a served source that is in no table of the new version and that no record names: its cause is unexplained,
    and the rule approves neither its source nor its page row, whatever the list says"""
    d, N = world('no_cause', {SRC: C[:2]}, C[1:2], {}, stack=[(C[1], '7.1', 1.05)])
    p = f'{d}/Run_SLSTB/master_catalog.csv'                                # the served catalog does not have its row either
    rows = [r for r in csv.DictReader(open(p)) if r['cand_id'] != C[0]]
    W.write_csv(p, W.MC_COLS, rows)
    a = assess(d, N)
    ls = a['page_losses']['losses']
    assert ls.cause('I', C[0])[::2] == ('unexplained', False) and left(a) == ({KEY: ['cause']}, {KEY, C[0]}), left(a)
    assert len(a['page_losses']['beyond']) == 1 and f'{C[0]}: unexplained' in a['page_losses']['beyond'][0], a['page_losses']
    # ... nor one that the removals' reasons do not hold at all
    del ls.why[C[0]], ls.memo[('I', C[0])]
    assert ls.cause('I', C[0]) == ('unexplained', 'in no table of the new version, and no record names it', False)
    assert [k for k, _t in ls.judge(KEY)] == ['cause'], ls.judge(KEY)


def test_the_queue_names_what_is_left():
    """what is left of a source must be on the main page as its queue shows it, not in its catalog alone"""
    a_, b_ = 'J0800+1001', 'J0802+1000'
    three = [(c, '7.1', 1.1) for c in C[:3]]
    for shown, new_multi, stack, hidden, kinds in (
            ({a_: C[2:3]}, {}, three[:2], a_, ['queue']), ({a_: C[1:3]}, {a_: C[1:3]}, three[:1], a_, ['queue']),
            ({a_: C[1:2], b_: C[2:3]}, {a_: C[1:2], b_: C[2:3]}, three[:1], b_, ['queue']),
            ({a_: C[1:2], b_: C[2:3]}, {a_: C[1:2], b_: C[2:3]}, three[:1], None, [])):
        d, N = world('queue', {SRC: C[:3]}, C[:3], shown, multi=(SRC,), new_multi=new_multi, stack=stack)
        q = f'{N}/judgements/{QI}'
        text = open(q).read()
        W.write(q, '\n'.join(x for x in text.splitlines() if not (hidden and hidden in x)) + '\n')
        assert not hidden or open(q).read() != text
        a = assess(d, N)
        assert left(a)[0].get(MKEY, []) == kinds and (MKEY in left(a)[1]) == bool(kinds), (shown, hidden, left(a))
        assert not hidden or left(a)[0].get(KEY, kinds) == kinds, left(a)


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
    # every loss approved, and a real-type label without a page row beside the row that disappears: refused for that alone
    W.label(U, 'I', 'J0759+1001', 'real', at=(120.0, 10.2))
    with W.patch((SR, 'deep_root', lambda: d), (SR, '_config_dir', lambda: d), (CFG.serve, 'SUBLST_REMOVALS_RECORD', ent)):
        out = W.refuses(TR.gate(U, U, (), checked=CHK, radius=W.RAD, evidence=W.evidence(d)), N)
        say = TR.describe(U, U, N, (), checked=CHK, radius=W.RAD, evidence=W.evidence(d))[0]
    assert 'than the list of losses Gregg accepted' in out and 'label real (judgements_I), stored as J0759+1001' in out, out
    assert 'the switch REFUSES (page losses beyond the accepted list)' in say, say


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
    assert rec['waits'] == PL.WAITS and PL.answered(rec) == '' and PL.AWAITING in rec['waits']['ruling'], rec['waits']   # question 6
    assert name and rec['ruling'] == PL.RULING and set(rec['new']) == {f'{h:02d}h {s}' for h in range(24) for s in 'IV'}, name
    assert {s: rec['counts'][s]['disappear'] for s in 'IV'} == {'I': 412, 'V': 199} == {s: len(rec['rows'][s]) for s in 'IV'}
    assert set(rec['nights']) == {f'{h:02d}h' for h in range(24)} and max(n for v in rec['nights'].values() for n in v) < '2026-12-07'
    # ... each lost detection with its cause, also of the 1,215 and 122 rows that stay; the sources of the multiples pages by name
    for s, stay, dets, multi in (('I', 1215, 2616, 1554), ('V', 122, 519, 269)):
        lost, c = rec['lost'][s], rec['counts'][s]
        assert set(rec['rows'][s]) <= set(lost) and len(lost) - len(rec['rows'][s]) == stay == c['fewer'], s
        n = {cause: 0 for row in lost.values() for cause in row}
        for row in lost.values():
            for cause, ms in row.items():
                n[cause] += len(ms)
        assert n == c['detection_causes'] and sum(n.values()) == dets and 'unexplained' not in n, (s, n)
        assert len(PL.listed(rec, s)) == dets, s
        assert sum(k.startswith(f'{s}_multi/') for k in rec['multiples']) == multi, s
    # ... and what becomes of each: of 1,554, 633 have no detection or one 10-minute window left or lost none, of 269 240
    n = {(k[0], c): 0 for k, c in rec['multiples'].items()}
    for k, c in rec['multiples'].items():
        n[(k[0], c)] += 1
    assert n == {('I', 'row gone'): 290, ('I', 'band gone'): 80, ('I', 'one window left'): 251, ('I', 'other name'): 614,
                 ('I', 'several names'): 277, ('I', 'same name'): 30, ('I', 'one image'): 10, ('I', 'others in the band'): 2,
                 ('V', 'row gone'): 156, ('V', 'band gone'): 1, ('V', 'one window left'): 69, ('V', 'other name'): 17,
                 ('V', 'several names'): 12, ('V', 'one image'): 14}, n


def main():
    tests = [test_causes, test_every_detection, test_labels, test_record, test_the_list, test_a_later_switch,
             test_how_a_source_leaves_the_multiples_page, test_question_6, test_no_cause,
             test_the_queue_names_what_is_left, test_multiples, test_counts, test_source_entry_for_a_test, test_gate, test_committed]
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
