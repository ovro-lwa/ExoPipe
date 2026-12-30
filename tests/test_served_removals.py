#!/usr/bin/env python3
"""Tests of the served-removals gate of the deep run (lib/serve/served_removals.py) and of the labels it reads (lib/serve/page_labels.py):
data-free, plain checks, runnable with python in seconds. Scratch under $TMPDIR.

    NUMPY_MADVISE_HUGEPAGE=0 /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_served_removals.py

A small served run, with the main pages of both Stokes and the former multiples catalogs, against new versions of it:
1. nothing lost, a detection under another name or on another source of its page: passed (test_nothing_lost, test_followed);
   the detections of a cell searched again are followed by their places, never by their names (test_renumbered);
2. each cause passes by its rule, and refuses once that rule stands in the configuration without its ruling (test_each_cause); a loss
   without a cause refuses, as does a record that contradicts itself, a missing record, a rule nobody approved (test_no_cause);
3. a page row labeled exactly "real" that would disappear refuses until its entry names it, under any name, with a label of another
   opinion beside it, with none but a position, or without one; lean-real and probably-real stop nothing (test_real_labels);
4. the entries of earlier rulings: read, and used only for the very cause they record (test_entries);
5. an incomplete served version, files without their columns, a fixed sample (test_files, test_samples);
6. the dry form, its derivation of the views, and the views stage (test_dry_form, test_derived_views, test_views_*);
7. where the labels of a deep run are (test_labels_on_deep_rows), and the configuration itself (test_config).

Run it as a script or under pytest (each test then asserts its own checks):

    env TMPDIR=<scratch> python -m pytest -q tests/test_served_removals.py
"""
import contextlib
import csv
import functools
import json
import os
import shutil
import sys
import tempfile
import types

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
TMP = os.path.join(tempfile.gettempdir(), 'exopipe3_tests_served_removals')

from exopipe.phase3.config import CFG                           # noqa: E402
from exopipe.phase3.core.record import Refusal                  # noqa: E402
from exopipe.phase3.lib.serve import served_removals as SR      # noqa: E402

FAILS, N = [], [0]
RULING = 'R-TEST-20261218'
LABEL = 'P3SX'                       # the deep run the gate switches

try:
    import pytest
except ImportError:                  # run as a script
    pytest = None
if pytest is not None:
    @pytest.fixture(autouse=True, scope='module')
    def _world():
        shutil.rmtree(TMP, ignore_errors=True)
        yield
        shutil.rmtree(TMP, ignore_errors=True)

    @pytest.fixture(autouse=True)
    def _each():
        """Every collected test: none of its checks failed (check records a failure without raising)."""
        before = len(FAILS)
        yield
        assert len(FAILS) == before, FAILS[before:]


def check(what, ok, detail=''):
    N[0] += 1
    if not ok:
        FAILS.append(f'{what}: {detail}')
        print('FAIL ', what, str(detail)[:900])


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        f.write(text)


@contextlib.contextmanager
def setting(section, **new):
    """The configuration's ``section`` with other values while it holds."""
    sec = getattr(CFG, section)
    old = {k: getattr(sec, k) for k in new}
    for k, v in new.items():
        setattr(sec, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(sec, k, v)


OPEN = 'catalog_conform.SUN_HOUR_PARTLY_OUTSIDE'


def without_ruling(key):
    """While it holds, the configuration's ``key`` ('section.KEY') stands without its ruling."""
    sec, k = key.split('.')
    return setting(sec, RULED={x: v for x, v in getattr(CFG, sec).RULED.items() if x != k})


WHERE = 'rank,source_id,identity_id,review_dir,band,ra,dec,pos_err_arcsec,best_snr,best_cand_id\n'      # a survivors file's columns


def position(sid):
    """'<ra>,<dec>' (deg) that the source name gives, '0.0,0.0' for another text"""
    h = sid[1:5] + sid[6:10]
    return f'{15 * int(h[:2]) + int(h[2:4]) / 4},{int(h[4:6]) + int(h[6:8]) / 60}' if len(h) == 8 and h.isdigit() else '0.0,0.0'


PLACED = ','.join((*SR.PLACE_COLS, 'peak_ra', 'peak_dec'))


def placed(c, at=None):
    """The row (PLACED) of the cand_id ``c``: its search peak ``at`` (RA, deg; default: that of its number), its fitted position elsewhere."""
    kind, lst, date, band, k = c.split('_') if c.count('_') == 4 else (c[0], '05h', '2030-01-01', '23MHz', c.split('_')[-1])
    ra = float(k) if at is None else at
    return f'{c},{lst},{date},{band},{kind.strip("D5F")},{ra + 0.05},10.05,{ra},10.0'


def served_run(d, rows=(), sources=(), queues=None, removed=None, snr=None, at=None):
    """A run directory: ``rows`` in both row files; ``sources`` [(catalog directory, band, source_id, identity_id, [cand_id])], the main
    catalogs' directories always; ``queues`` {name: [page ids]} under judgements/ (default: each main page's names every source of its
    catalog); ``removed`` {cand_id: reason}, the run's own removal record; ``snr`` {cand_id: S/N} of the member files; ``at`` {cand_id:
    RA of its search peak} (placed)."""
    for name in SR.ROW_FILES:
        write(f'{d}/{name}', PLACED + '\n' + ''.join(f'{placed(c, (at or {}).get(c))}\n' for c in rows))
    for sub in SR.REQUIRED_DIRS:
        os.makedirs(f'{d}/{sub}', exist_ok=True)
    if removed is not None:
        with open(f'{d}/{SR.REMOVED_FILE}', 'w', newline='') as f:
            csv.writer(f).writerows([(*PLACED.split(',')[:7], 'removal_reason'), *(         # (removed before the fit: no peak_ra)
                (*placed(c, (at or {}).get(c)).split(',')[:5], (at or {}).get(c, float(c[-4:])), 10.0, why) for c, why in removed.items())])
    if queues is None:
        queues = {f'queue_p3s3_{S}.txt': [f'{s[2]}_05h_2030-01-01_{s[1]}' for s in sources if s[0] == f'source_catalogs_{S}'] for S in 'VI'}
    for name, ids in queues.items():
        write(f'{d}/judgements/{name}', f'# queue_name: {name}\n' + ''.join(f'{i}\n' for i in ids))
    by = {}
    for sub, band, sid, ident, members in sources:
        by.setdefault((sub, band), []).append((sid, ident, members))
    for (sub, band), lst in by.items():
        write(f'{d}/{sub}/{band}_sources_survivors.csv', WHERE + ''.join(
            f'r{i},{sid},{ident},x,{band},{position(sid)},60.0,7.5,{(m or [""])[0]}\n' for i, (sid, ident, m) in enumerate(lst)))
        write(f'{d}/{sub}/{band}_source_members.csv', 'source_id,band,cand_id,det_snr\n'
              + ''.join(f'{sid},{band},{c},{(snr or {}).get(c, "")}\n' for sid, _, members in lst for c in members))
    return d


def gate(S, W, entries=(), U=None, label=LABEL):
    """(passed detail or None, refusal text or None, the gate). ``U``: the served path (default: S itself)."""
    g = SR.gate(U or S, S, entries, label)
    try:
        return g(W)[1], None, g
    except Refusal as e:
        return None, str(e), g


def vd(k, S='V', night='2030-01-01', band='23MHz'):
    return f'{S}D_05h_{night}_{band}_{k:04d}'


# the served run of the gate's tests. Stokes V: A of two detections, B of one, C of two bands; Stokes I: E; F and G are rows of the former
# multiples catalogs alone, F with a detection below 7 sigma, one above, and one that the catalog had removed before
A1, A2, B1, C1, C2 = vd(1), vd(2, night='2030-01-02'), vd(3), vd(4), vd(5, band='27MHz')
E1, E2, F1, F2, F3, OFF = vd(6, 'I'), vd(7, 'I'), 'FI5_05h_2030-01-01_23MHz_0008', vd(9, 'I'), vd(10, 'I'), vd(11)
NAME = dict(A='J0001+0001', B='J0002+0002', C='J0003+0003', E='J0005+0005', F='J0006+0006')
ROWS = [A1, A2, B1, C1, C2, E1, E2, F2, OFF]        # (OFF: a catalog row on no page)
V, I, MULTI = 'source_catalogs_V', 'source_catalogs_I', 'views/source_catalogs_I_multi'


def src(k, members, sub=V, band='23MHz', name=None):
    return sub, band, name or NAME[k], NAME[k], list(members)


MAIN = [src('A', (A1, A2)), src('B', (B1,)), src('C', (C1,)), src('C', (C2,), band='27MHz'), src('E', (E1, E2), I)]
TABLE = ('per-band per-Stokes table: [el25-35] table: parent S=7 at 1.25 bw (image-pixel) < 1.25 (bin 5-8) (Gregg 2026-09-05/06)')


def served(name='S', **kw):
    d = f'{TMP}/{name}/served/Run'
    if not os.path.isdir(d):
        served_run(d, **dict(dict(rows=ROWS, sources=MAIN + [src('F', (F1, F2, F3), MULTI)], removed={F3: TABLE, vd(99): TABLE},
                                  snr={F1: 6.5, F2: 9.0, F3: 8.0},
                                  queues={'queue_p3s3_V.txt': [f'{NAME[k]}_05h_2030-01-01_{b}' for k, b in (
                                      ('A', '23MHz'), ('B', '23MHz'), ('C', '23MHz'), ('C', '27MHz'))],
                                          'queue_p3s3_I.txt': [f'{NAME["E"]}_05h_2030-01-01_23MHz'],
                                          'queue_p3s3_I_multi.txt': [f'{NAME["F"]}_05h_2030-01-01_23MHz']}), **kw))
    return d


def judged_again(W, rows):
    """W's judge-again report (served_removals.REASON_REPORT): one line per (cand_id, rule) of ``rows``."""
    from exopipe.phase3.lib.catalog import conform_check as CC
    write(f'{W}/{SR.REASON_REPORT}', ','.join(CC.JUDGE_AGAIN_COLS) + '\n' + ''.join(
        ','.join({'level': 'row', 'rule': rule, 'cand_id': c}.get(k, '') for k in CC.JUDGE_AGAIN_COLS) + '\n' for c, rule in rows))


STACK, SIZE78, BELOW7 = SR.SINGLE_TESTS


def builder_records(W, tests):
    """The builder's records of the version ``W`` with ``tests`` {cand_id: (test, value)}: the sigma-stack test's (S/N, limit), the size
    test's best S/N, the 7 sigma test's best S/N; each detection its own source, by its cand_id."""
    for S in 'VI':
        mine = {c: t for c, t in tests.items() if c.split('_')[0].strip('D5F') == S}
        write(f'{W}/selected_{S}_sb.csv', 'cand_id,lst\n' + ''.join(f'{c},05h\n' for c in mine))
        write(f'{W}/selected_{S}_wb.csv', 'cand_id,lst\n')
        for band in {c.split('_')[3] for c in mine}:
            at, d = {c: t for c, t in mine.items() if c.split('_')[3] == band}, f'{W}/source_catalogs_{S}_sb/{band}_'
            write(d + 'sigma_stack_singleton_removed.csv', 'cand_id,snr,sstack,thr\n' + ''.join(
                f'{c},{v[0]},{v[1] / 7},{v[1]}\n' for c, (t, v) in at.items() if t == STACK))
            rest = {c: x for c, x in at.items() if x[0] != STACK}
            write(d + 'source_members.csv', 'source_id,band,cand_id\n' + ''.join(f'{c},{band},{c}\n' for c in rest))
            write(d + 'sources_master.csv', 'source_id,band,lst_cells,best_snr,promotion\n' + ''.join(
                f'{c},{band},05h,{v},\n' for c, (_t, v) in rest.items()))
            write(d + 'sources_removed_gate78.csv', 'source_id,band,lst_cells,best_snr,gate_7_8\n' + ''.join(
                f'{c},{band},05h,{v},size 1.9 beams\n' for c, (t, v) in rest.items() if t == SIZE78))


n_version = [0]


def version(lose=(), judged=(), tests=None, sources=None, **kw):
    """A new version of the served run: without the detections ``lose`` in its catalog; ``judged`` [(cand_id, rule)] in its judge-again report
    (None: no report); ``tests`` {cand_id: (test, value)}, detections that stay in the catalog and on no page (tested); ``sources``: its
    main catalogs' (default: the served ones, without those detections)."""
    n_version[0] += 1
    W, off = f'{TMP}/new/{n_version[0]}/Run', {*lose, *(tests or {})}
    keep = MAIN if sources is None else sources
    served_run(W, **dict(dict(rows=[c for c in ROWS if c not in lose], sources=[
        (*s[:4], m) for s in keep for m in [[c for c in s[4] if c not in off]] if m or not s[4]]), **kw))
    if judged is not None:
        judged_again(W, judged)
    builder_records(W, tests or {})
    return W


FORMER = {F1: SR.FORMER_CHAIN, F2: BELOW7, F3: 'table'}         # what became of F's detections in every version by default
GONE = dict(tests={F2: (BELOW7, 6.2)})                          # ... the records of the new version that say so


def losses(W):
    """{cand_id: its line} of the list beside the version ``W``."""
    with open(os.path.join(os.path.dirname(W), SR.LIST_FILE), newline='') as f:
        return {r['cand_id']: r for r in csv.DictReader(f)}


def line(sid, c, act='classify', **kw):
    return json.dumps(dict(action=act, scope='source', source_id=sid, judge_confidence=c, **kw)) + '\n'


@contextlib.contextmanager
def labeled(S, **journals):
    """The served run ``S`` with these journals ({directory: text}) while it holds."""
    for d, text in journals.items():
        write(f'{S}/{d}/judgements.jsonl', text)
    try:
        yield
    finally:
        for d in journals:
            shutil.rmtree(f'{S}/{d}')


def test_nothing_lost():
    S = served('same', sources=MAIN, queues=None, removed=None)
    W = version(judged=None)
    ok, why, g = gate(S, W)
    check('nothing lost: passed, no record is asked for, an empty list beside the version', ok and why is None and '0 detections lost' in ok
          and ': none; no page row labeled real' in ok and losses(W) == {} and g.lines == [] and g.record['pages'] == {}, (ok, why, g.lines))
    st = SR.read_state(served())
    check('read_state: the rows of both files, every catalog\'s sources by (catalog, band, source_id) with identity, members and S/N, the '
          'queues, the rows removed before, and what the run lacks',
          st['rows'] == {n: set(ROWS) for n in SR.ROW_FILES} and len(st['sources']) == 6
          and st['sources'][('V', '23MHz', NAME['A'])]['members'] == {A1, A2}
          and st['sources'][('I_multi', '23MHz', NAME['F'])] == dict(identity=NAME['F'], members=frozenset((F1, F2, F3)),
                                                                     snr={F1: 6.5, F2: 9.0, F3: 8.0})
          and st['queues']['queue_p3s3_V.txt'][(NAME['C'], '27MHz')] == [f'{NAME["C"]}_05h_2030-01-01_27MHz']
          and st['removed'] == {F3, vd(99)} and 'source_catalogs_V_fsb' in st['absent'] and 'judgements/queue_strat_V.txt' in st['absent'], st)
    ok, why, _ = gate(S, version(judged=None, rows=ROWS + [vd(20)], sources=MAIN + [src('F', (vd(20),))]))
    check('a new row and a new source: passed', ok and why is None and '0 detections lost' in ok, why)


def test_followed():
    """A served detection is followed, not its source: on the page under another name, split or merged is no loss."""
    S = served('same', sources=MAIN, queues=None, removed=None)
    rest = [s for s in MAIN if s[2] not in (NAME['A'], NAME['B'])]
    for what, new in (('renamed, with another identity', [('source_catalogs_V', '23MHz', 'J0001+0009', 'X', [A1, A2]), src('B', (B1,))]),
                      ('split', [src('A', (A1,)), src('A', (A2,), name='J0001+0002'), src('B', (B1,))]),
                      ('merged with another', [src('B', (A1, A2, B1))])):
        ok, why, g = gate(S, version(judged=None, sources=rest + new))
        check(f'a source {what}: no loss', ok and why is None and g.record['pages'] == {}, why)
    for what, new in (('another band', src('A', (A2,), band='27MHz')), ('the other Stokes', src('A', (A2,), I)), ('no source', None)):
        W = version(judged=None, sources=rest + [src('A', (A1,)), src('B', (B1,))] + ([new] if new else []))
        ok, why, _ = gate(S, W)
        check(f'a detection on {what}, still in the catalog: a loss of its page', ok is None and why
              and f'  V {NAME["A"]}: {A2} (23MHz): {SR.UNEXPLAINED} - in the new catalog, on no page: no record of a test' in why
              and '1 losses without an approved rule' in why, why)
    ok, why, _ = gate(S, version(judged=None, queues={'queue_p3s3_V.txt': [f'{NAME["A"]}_05h_2030-01-01_23MHz'],
                                                      'queue_p3s3_I.txt': [f'{NAME["E"]}_05h_2030-01-01_23MHz']}))
    check('sources that the new queue does not name are on no page: a loss of each detection', ok is None and why
          and '3 losses without an approved rule' in why and all(f': {c} (' in why for c in (B1, C1, C2)), why)
    bare = served('bare', sources=[src('B', ())] + MAIN[2:], queues=None, removed=None)
    ok, why, _ = gate(bare, version(judged=None, sources=[src('B', ())] + MAIN[2:]))
    check('a source without a recorded member stands for itself', ok and why is None, why)
    ok, why, _ = gate(bare, version(sources=MAIN[2:]))
    check('... gone: a loss, by its name', ok is None and f'V {NAME["B"]}: {NAME["B"]} (23MHz)' in (why or ''), why)


def test_each_cause():
    """Each cause passes by its rule, with the counts and the list, and refuses when its rule has no ruling."""
    S = served()
    cases = [(rule, c, dict(lose=[c], judged=[(c, rule)])) for rule in (
        'elevation', 'daytime', 'sun limits', 'jupiter-track', 'table', 'noise', 'row-line', 'size', 'excluded') for c in (B1, E1)]
    cases += [(STACK, c, dict(tests={c: (STACK, (8.1, 8.4))})) for c in (B1, E1)]
    cases += [(SIZE78, c, dict(tests={c: (SIZE78, 7.5)})) for c in (B1, E1)]
    cases += [(BELOW7, c, dict(tests={c: (BELOW7, -6.9)})) for c in (B1, E1)]
    cases += [('table', OFF, dict(lose=[OFF], judged=[(OFF, 'table')]))]
    for cause, c, kw in cases:
        page = '' if c == OFF else 'V' if c == B1 else 'I'
        row, key = {B1: NAME['B'], E1: NAME['E'], OFF: ''}[c], SR.RULES[cause]
        key = key[page] if isinstance(key, dict) else key
        W = version(**dict(kw, tests={**GONE['tests'], **kw.get('tests', {})}))
        ok, why, g = gate(S, W)
        ids = ', '.join(CFG.ruled(key))
        got = losses(W) if ok else {}
        at = g.record['pages'].get(page or 'catalog, Stokes V', {})
        check(f'{cause} ({c}): passed by its rule, counted, listed with its rule and ruling', ok and why is None
              and any(x.startswith(f'  {cause}: ') and x.endswith(f'({key}: {ids})') for x in g.lines) and cause in at.get('causes', {})
              and got[c]['cause'] == cause and got[c]['rule'] == key and got[c]['ruling'] == ' '.join(CFG.ruled(key))
              and got[c]['page_row'] == row and got[c]['the_row'] == {'V': 'disappears', 'I': 'stays', '': ''}[page]
              and {k: v['cause'] for k, v in got.items() if k in FORMER} == FORMER, (why, g.lines, got.get(c)))
        with without_ruling(key):
            ok, why, _ = gate(S, W)
        check(f'{cause} ({c}): refused while its rule has no ruling, nothing asked of Gregg', ok is None and why
              and f': {c} (' in why and f' - {key} stands in the configuration without a ruling' in why
              and 'for us to repair, not a question to Gregg' in why and "needs Gregg's word" not in why, why)
    # OPEN with Gregg (2026-12-27): the hour of which only a part lies outside the Sun limits. Its key has no ruling, so the switch waits
    # for one; the answer is entered in catalog_conform.RULED, and nothing else changes
    key, W = OPEN, version(**dict(GONE, lose=[B1], judged=[(B1, 'sun limits (part of the hour)')]))
    ok, why, _ = gate(S, W)
    with setting('catalog_conform', RULED=dict(CFG.catalog_conform.RULED, SUN_HOUR_PARTLY_OUTSIDE='R-GREGG-HIS-ANSWER')):
        ok2, why2, g = gate(S, W)
    check('an hour partly outside the Sun limits: refused until its key stands with a ruling, passed by it then', ok is None
          and f'{key} stands in the configuration without a ruling' in (why or '') and ok2 and why2 is None
          and losses(W)[B1]['ruling'] == 'R-GREGG-HIS-ANSWER', (ok, why, ok2, why2))
    W = version(**GONE)
    for c, key in ((F1, 'serve.DEEP_RETIRED_SNR_FLOOR'), (F3, 'catalog_conform.TABLE_XM_EXEMPT')):
        with without_ruling(key):
            ok, why, _ = gate(S, W)
        check(f'a detection of the former multiples pages alone ({FORMER[c]}): refused while its rule has no ruling', ok is None and why
              and '1 losses without' in why and f': {c} (' in why and f'{key} stands in the configuration without a ruling' in why, why)
    ok, why, g = gate(S, version(lose=[A1, B1], judged=[(A1, 'table'), (B1, 'table')], tests={**GONE['tests'], A2: (STACK, (7.1, 8.4))}))
    check('the counts: detections and page rows by page and cause, the rows that disappear and those that stay', ok and why is None
          and g.record['pages']['V'] == dict(detections=3, rows_that_disappear=2, rows_that_stay=0, causes={'table': [2, 2], STACK: [1, 1]})
          and g.lines[g.lines.index('V: 3 detections lost; 2 page rows disappear, 0 stay with fewer detections') + 1].startswith(
              '  table: 2 detections of 2 page rows (catalog_conform.TABLE_XM_EXEMPT: ')
          and g.record['pages']['I'] == dict(detections=3, rows_that_disappear=1, rows_that_stay=0, causes={
              SR.FORMER_CHAIN: [1, 1], BELOW7: [1, 1], 'table': [1, 1]}), (why, g.lines, g.record))
    ok, why, g = gate(S, version(lose=[C2], judged=[(C2, 'table'), (C2, 'elevation'), (C2, 'size')], **GONE))
    check('several rules judged one row: the first in production\'s order counts', ok and why is None and 'V: 1, 0 rows disappear' in ok
          and g.record['pages']['V']['causes'] == {'elevation': [1, 1]}, (why, g.lines))


def test_renumbered():
    """A cell searched again numbers its detections anew: each served one is followed by the place of its search peak, never by its name."""
    S = served()
    n1, n2, n3 = vd(41), vd(42), vd(43)                     # new names in the cell of A1, B1 and C1 (Stokes V, 2030-01-01, 23 MHz)
    rows = [c for c in ROWS if c not in (A1, B1, C1)]
    rest = [src('C', (C2,), band='27MHz'), src('E', (E1, E2), I)]
    now = dict(rows=rows + [n1, n2, n3], sources=rest + [src('A', (n1, A2)), src('B', (n2,)), src('C', (n3,))])
    at = {n1: 1.0, n2: 3.0, n3: 4.0}
    ok, why, g = gate(S, version(**dict(GONE, at=at, **now)))
    check('every detection of the cell has another name at its place: nothing of it is lost', ok and why is None
          and 'V' not in g.record['pages'], (why, g.lines))
    # the names go round: A1 is now what B1 was, B1 what A1 was; A's page row keeps its detection under the name B1
    turned = dict(rows=ROWS, sources=rest + [src('A', (B1, A2)), src('B', (A1,)), src('C', (C1,))], at={A1: 3.0, B1: 1.0})
    ok, why, g = gate(S, version(**dict(GONE, **turned)))
    check('two detections exchange their names: nothing is lost', ok and why is None and 'V' not in g.record['pages'], (why, g.lines))
    # the served name A1 stands on A's page, but for another detection; no new one is at A1's place
    ok, why, g = gate(S, version(**dict(GONE, at={A1: 50.0})))
    check('a served name that another detection has now is no proof: refused as unexplained', ok is None and why
          and f': {A1} (23MHz): {SR.UNEXPLAINED} - no record of the version names it' in why and '1 losses without' in why, why)
    # the judge-again removed the detection under its new name, which the list gives; the served name in the report is another detection
    gone = dict(now, rows=rows + [n1, n3], sources=rest + [src('A', (n1, A2)), src('C', (n3,))])
    W = version(**dict(GONE, at=at, removed={n2: TABLE}, judged=[(n2, 'table')], **gone))
    ok, why, g = gate(S, W)
    got = losses(W).get(B1, {}) if ok else {}
    check('removed under its new name: passed by the rule, the list gives both names', ok and why is None and got['cause'] == 'table'
          and n2 in got['why'] and got['page_row'] == NAME['B'], (why, g.lines, got))
    ok, why, _ = gate(S, version(**dict(GONE, at={**at, B1: 60.0}, removed={B1: TABLE}, judged=[(B1, 'table')], **gone)))
    check('the report names the served name, now of another detection: unexplained', ok is None and f': {B1} (' in (why or '')
          and SR.UNEXPLAINED in why, why)
    # the builder's test of the new name
    W = version(**dict(gone, rows=rows + [n1, n2, n3], at=at, tests={n2: (STACK, (8.1, 8.4)), **GONE['tests']}))
    ok, why, _ = gate(S, W)
    got = losses(W).get(B1, {}) if ok else {}
    check('left off the page under its new name: passed by the test', ok and why is None and got['cause'] == STACK and n2 in got['why'],
          (why, got))
    # what is near is not the same; two at one place are none; another night's detection at the place is none
    for what, more, places_ in (('0.2 arcmin away', [n2], {n2: 3.0 + 0.2 / 60}), ('two at its place', [n2, vd(44)], {n2: 3.0, vd(44): 3.0}),
                                ('at its place on another night', [vd(45, night='2030-01-03')], {vd(45, night='2030-01-03'): 3.0})):
        ok, why, _ = gate(S, version(**dict(GONE, at={**at, **places_}, rows=rows + [n1, n3, *more],
                                            sources=rest + [src('A', (n1, A2)), src('C', (n3,)), src('B', more)])))
        check(f'a new detection {what}: the served one is not found, refused', ok is None and f': {B1} (' in (why or ''), why)
    ok, why, g = gate(S, version(**dict(GONE, at={**at, vd(44): 3.0}, removed={vd(44): TABLE}, **now)))
    check('a removed one at the same place beside the one in the catalog: the catalog\'s counts', ok and why is None
          and 'V' not in g.record['pages'], (why, g.lines))
    W = version(**GONE)
    write(f'{W}/master_catalog.csv', open(f'{W}/master_catalog.csv').read().replace(',1.05,10.05,1.0,', ',,10.05,,'))
    ok, why, _ = gate(S, W)
    check('a detection without a position: refused', ok is None and f'{A1} has no position' in (why or ''), why)
    st = SR.read_state(served())
    check('no cell searched again: the state itself, no names', SR.followed(st, st) == (st, {}))


def test_no_cause():
    """What no approved rule explains refuses: a fault for us, never a question to Gregg."""
    S = served()
    bad = {f'{t}: {what}': dict(tests={B1: (t, v)}) for t, what, v in (
        (STACK, 'an S/N above its limit', (9.1, 8.4)), (SIZE78, 'an S/N not between 7 and 8', 8.2), (BELOW7, 'an S/N of 7', 7.0))}
    bad.update({'a rule that has no key (duplicate)': dict(lose=[B1], judged=[(B1, 'duplicate')]),
                'no line of the judge-again names it': dict(lose=[B1], judged=[(A1, 'table')]),
                'a row on no page, no line names it': dict(lose=[OFF], judged=[(A1, 'table')])})
    for what, kw in bad.items():
        c = OFF if 'no page' in what else B1
        ok, why, _ = gate(S, version(**dict(kw, tests={**GONE['tests'], **kw.get('tests', {})})))
        check(f'{what}: refused, the detection named', ok is None and why and '1 losses without an approved rule' in why
              and f'  {"on no page " if c == OFF else "V " + NAME["B"]}: {c} (23MHz): ' in why and 'not a question to Gregg' in why
              and 'not sealed, not switched' in why, why)
    W = version(lose=[B1], judged=[], **GONE)
    os.remove(f'{W}/{SR.REASON_REPORT}')
    ok, why, _ = gate(S, W)
    check('no judge-again report in a version that lost a row: refused, the file named', ok is None and f'{SR.REASON_REPORT} absent' in (why or ''), why)
    ok, why, _ = gate(S, version(lose=[B1], judged=[(B1, 'altitude')], **GONE))
    check('a report naming a rule that the judge-again does not have: refused', ok is None and "rule 'altitude' is not one of" in (why or ''), why)
    for what, kw in (('at 7 sigma', dict(snr={F1: 7.0, F2: 9.0, F3: 8.0})), ('of no S/N', dict(snr={F2: 9.0, F3: 8.0}))):
        ok, why, _ = gate(served('chain' + what.replace(' ', '_'), **kw), version(**GONE))
        check(f'a detection of the former multiples chain {what}: its floor does not explain it, refused', ok is None
              and f'  I {NAME["F"]}: {F1} (23MHz): {SR.UNEXPLAINED} - ' in (why or '') and '1 losses without' in why, why)
    ok, why, _ = gate(served('undeclared', removed={F3: 'somebody took it out'}), version(**GONE))
    check('a detection removed before, for a reason that no rule writes: refused', ok is None and '1 losses without' in (why or '')
          and 'removed from the catalog before: somebody took it out' in why, why)
    W = version(**GONE)
    write(f'{W}/{MULTI}/23MHz_sources_survivors.csv', WHERE)
    ok, why, _ = gate(S, W)
    check('a version that still holds a product of the former multiples pages: refused', ok is None and 'the multiples pages are retired' in (why or ''), why)


def test_real_labels():
    """A page row labeled exactly "real" disappears only with an entry; nothing else that Gregg labeled stops a version."""
    S = served()
    W = version(lose=[A1, A2, B1], judged=[(c, 'table') for c in (A1, A2, B1)], **GONE)
    a, b, at = NAME['A'], NAME['B'], position(NAME['A']).split(',')
    key = f'judgements_V:{a}'

    def run(entries=(), W=W, **journals):
        with labeled(S, **journals):
            return gate(S, W, [(LABEL, *e) for e in entries])
    ok, why, g = run(judgements_V=line(a, 'fp') + line(a, 'real'))
    check('a row labeled real that would disappear: refused, with the numbers and the key of its entry; what has a cause is no fault',
          ok is None and why and "1 page rows with the label \"real\" would disappear. That needs Gregg's word" in why
          and f'  {a} on page V disappears (2 detections, lost: 2 table). Its label "real" (judgements_V); the key of an approval: {key}' in why
          and 'without an approved rule' not in why, why)
    ok, why, g = run([(key, RULING)], judgements_V=line(a, 'real'))
    check('... with an entry that names it: passed, named with the ruling', ok and why is None and g.record['real_approved'] == [key]
          and [x for x in g.lines if x.startswith(('labeled', 'approval'))] == [f'labeled real, approved to leave: {key} ({RULING})'], (why, g.lines))
    for what, e in (('of another run', ('P3SY', key, RULING)), ('of the row beside it', (LABEL, f'judgements_V:{b}', RULING)),
                    ('of its source', (LABEL, f'V/23MHz:{a}', RULING)), ('of its journal of the multiples', (LABEL, f'judgements_V_multi:{a}', RULING))):
        with labeled(S, judgements_V=line(a, 'real')):
            ok, why, _ = gate(S, W, [e])
        check(f'... with an entry {what}: refused', ok is None and '1 page rows with the label' in (why or ''), why)
    for what, text in (('lean-real', line(a, 'lean-real')), ('probably-real', line(a, 'probably-real'))):
        ok, why, g = run(judgements_V=text)
        check(f'a row labeled {what} that disappears: passed, named', ok and why is None
              and f'labeled lean-real or probably-real, the page row disappears: {a} (page V, {what})' in g.lines
              and g.record['lean_or_probably_real'] == [f'V {a} {what}'], (why, g.lines))
    for what, text in (('retracted', line(a, 'real') + line(a, 'real', 'retract')), ('FP since', line(a, 'real') + line(a, 'fp'))):
        ok, why, g = run(judgements_V=text)
        check(f'a label "real" {what}: passed', ok and why is None and 'labeled' not in '\n'.join(g.lines), (why, g.lines))
    for d in ('judgements_V_multi', 'judgements_fpsample_V_20301022'):
        ok, why, _ = run(**{d: line(a, 'real')})
        check(f'a label "real" in {d}: refused, that journal named', ok is None and f'({d}); the key of an approval: {d}:{a}' in (why or ''), why)
    ok, why, _ = run(judgements_I=line(a, 'real', src_ra=200, src_dec=40))
    check('a label "real" of the other Stokes is not of this row: passed', ok and why is None, why)
    # its labels disagree: one verdict "real" is enough
    conflict = json.dumps(dict(action='conflict', source_id=a, verdicts=[dict(judge_confidence='fp'), dict(judge_confidence='real')])) + '\n'
    with labeled(S, judgements_V=''):
        write(f'{S}/judgements_V/merge_conflicts.jsonl', conflict)
        ok, why, _ = gate(S, W)
        ok_, why_, _ = gate(S, W, [(LABEL, key, RULING)])
    check('a row whose labels disagree, one of them "real": refused; with its entry passed', ok is None and '1 page rows with the label' in (why or '')
          and f'the key of an approval: {key}' in why and ok_ and why_ is None, (why, why_))
    # under another name, placed by its position
    ok, why, _ = run(judgements_V=line('J0009+0009', 'real', src_ra=at[0], src_dec=at[1]))
    check('a label "real" under a name that no row has, at the position of the row: refused, both names', ok is None
          and f'"real" (judgements_V, stored as J0009+0009); the key of an approval: {key}' in (why or ''), why)
    # of no row: every row within one beam (23 MHz: 13.1 arcmin) counts, without a position every row of its Stokes
    for dec, near in ((float(at[1]) + 0.215, True), (float(at[1]) + 0.225, False)):
        text = line('J0009+0009', 'real', src_ra=at[0], src_dec=dec)
        ok, why, _ = run(judgements_V=text)
        check(f'a label "real" of no page row, {(dec - float(at[1])) * 60:.1f} arcmin from the row that disappears: ' + ('refused' if near else 'passed'),
              (ok is None and 'Within one beam of it lies a label without a page row "real" (judgements_V, stored as J0009+0009)' in (why or '')
               and '1 page rows' in why and 'the key of an approval: judgements_V:J0009+0009' in why) if near else ok and why is None, why)
    ok, why, _ = run([('judgements_V:J0009+0009', RULING)], judgements_V=line('J0009+0009', 'real', src_ra=at[0], src_dec=float(at[1]) + .215))
    check('... with an entry of the label: passed', ok and why is None, why)
    ok, why, _ = run(judgements_V=line('J0009+0009', 'real'))
    check('a label "real" of no page row without a position: it could be any row of its Stokes that disappears, refused', ok is None
          and '2 page rows with the label' in (why or '') and 'It could be the row of a label whose position no record gives, "real"' in why, why)
    lst = f'{S}/TRANSIENT_LIST_P3SX_20300101T0000.csv'              # ... and with one that a published list of the run gives: on that row
    write(lst, LIST + f'J0009+0009,V,J0009+0009,23MHz,{at[0]},{at[1]},9.0\n')
    ok, why, _ = run(judgements_V=line('J0009+0009', 'real'))
    os.remove(lst)
    check('... whose position a list of the run gives: the label of that row, refused for it alone', ok is None and '1 page rows' in (why or '')
          and f'  {a} on page V disappears' in why and 'Its label "real" (judgements_V, stored as J0009+0009)' in why, why)
    f_at = position(NAME['F']).split(',')
    ok, why, _ = run(judgements_I=line('J0009+0009', 'real', src_ra=f_at[0], src_dec=f_at[1]))
    check('a label "real" at the position of a row of the former multiples pages alone: the label of that row, refused', ok is None
          and '1 page rows' in (why or '') and f'  {NAME["F"]} on page I disappears' in why
          and f'Its label "real" (judgements_I, stored as J0009+0009); the key of an approval: judgements_I:{NAME["F"]}' in why, why)
    ok, why, _ = run(judgements_I=line('J0009+0009', 'real'))
    check('... and none of the other Stokes but that of the former multiples pages', ok is None and '1 page rows with the label' in (why or '')
          and f'  {NAME["F"]} on page I disappears (3 detections, lost: ' in why, why)
    ok, why, g = run(judgements_V=line('J0009+0009', 'lean-real'))
    check('a label lean-real of no page row: passed, no row named for it', ok and why is None and 'labeled' not in '\n'.join(g.lines), (why, g.lines))
    # whether the row goes is said by its detections, not by its name
    rest = [s for s in MAIN if s[2] != a]
    ok, why, g = run(W=version(lose=[A1], judged=[(A1, 'table')], sources=rest + [(V, '23MHz', 'J0001+0009', 'J0001+0009', [A2])],
                               **GONE), judgements_V=line(a, 'real'))
    check('a row labeled real, one detection lost and the other on the page under another name: it stays, passed', ok and why is None
          and f'labeled real, {a} on page V stays with fewer detections: 2 detections, lost: 1 table' in g.lines, (why, g.lines))
    ok, why, _ = run(W=version(lose=[A1, A2], judged=[(A1, 'table'), (A2, 'table')], rows=[c for c in ROWS if c not in (A1, A2)] + [vd(20)],
                               sources=rest + [src('A', (vd(20),))], **GONE), judgements_V=line(a, 'real'))
    check('... all lost, its name on a row of another detection: it disappears, refused', ok is None and f'{a} on page V disappears (2 detections'
          in (why or ''), why)
    # it stays with fewer detections
    few = version(lose=[A1, C2], judged=[(A1, 'table'), (C2, 'elevation')], **GONE)
    ok, why, g = run(W=few, judgements_V=line(a, 'real') + line(NAME['C'], 'real') + line(b, 'real'))
    check('rows labeled real that stay with fewer detections: passed, each named with the numbers; one that loses none is not, nor counted', ok and why is None
          and g.record['pages']['V']['rows_that_stay'] == 2
          and [x for x in g.lines if x.startswith('labeled')] == [
              f'labeled real, {a} on page V stays with fewer detections: 2 detections, lost: 1 table',
              f'labeled real, {NAME["C"]} on page V stays with fewer detections: 2 detections, lost: 1 elevation']
          and g.record['real_with_fewer'] == {f'V {a}': '2 detections, lost: 1 table', f'V {NAME["C"]}': '2 detections, lost: 1 elevation'}, (why, g.lines))
    check('... the one line of the seal counts them and names the note', ok.endswith('; no page row labeled real disappears without an approval, 2 '
                                                                                   'stay with fewer detections (named in the note "served removals" of this unit)'), ok)
    ok, why, g = run(W=few, judgements_V=line(b, 'real'))
    check('... none: said', ok and ok.endswith('without an approval, none stays with fewer detections'), (ok, why))
    ok, why, g = run([(key, RULING)], W=few, judgements_V=line(a, 'real'))
    check('an entry for a label whose row stays: passed, named as unused', ok and why is None and g.record['unused_approvals'] == [key]
          and f'approval {key} ({RULING}) is unused: no label "real" of that name would lose its page row' in g.lines, (why, g.lines))
    ok, why, g = run([(key, RULING)], W=few, judgements_V=line('J0009+0009', 'real', src_ra=at[0], src_dec=at[1]))
    check('... under another name in the journal: the entry of the page row matches this label', ok and why is None
          and g.record['unused_approvals'] == [key] and g.record['unmatched_approvals'] == [], (why, g.record))
    ok, why, _ = run(W=version(lose=[A1, A2], judged=[(A1, 'table')], **GONE), judgements_V=line(a, 'real'))
    check('a loss without a cause and a label: both said, each for whom it is', ok is None and '1 losses without an approved rule' in (why or '')
          and '1 page rows with the label "real"' in why and f'(2 detections, lost: 1 table, 1 {SR.UNEXPLAINED})' in why, why)


def test_entries():
    """The entries of the configuration, and what one of an earlier ruling still does."""
    S = served()
    # by name, for the cause it records: only where no rule of the configuration stands behind that cause
    W = version(lose=[B1], judged=[(B1, 'duplicate')], **GONE)
    for what, e, passes in (('that cause', (LABEL, B1, RULING, 'duplicate'), True), ('another cause', (LABEL, B1, RULING, 'table'), False),
                            ('no cause', (LABEL, B1, RULING), False), ('that cause, of another run', ('P3SY', B1, RULING, 'duplicate'), False),
                            ('that cause, of its source', (LABEL, f'V/23MHz:{NAME["B"]}', RULING, 'duplicate'), False)):
        ok, why, g = gate(S, W, [e])
        check(f'a loss that no rule explains, its entry with {what}: ' + ('passed' if passes else 'refused'), (
            ok and why is None and losses(W)[B1]['rule'] == 'approved by name' and losses(W)[B1]['ruling'] == RULING
            and f'  duplicate: 1 detections of 1 page rows (approved by name: {RULING})' in g.lines) if passes else
              ok is None and f': {B1} (23MHz): duplicate' in (why or ''), (why, g.lines))
    ok, why, _ = gate(S, version(lose=[B1], judged=[], **GONE), [(LABEL, B1, RULING, SR.UNEXPLAINED)])
    check('an entry whose cause is "unexplained" passes nothing: a loss without a cause refuses', ok is None and f': {B1} (23MHz): ' in (why or ''), why)
    # those that approve nothing: each by name with the reason, history as a count
    W, typo, off = version(lose=[B1, A1], judged=[(B1, 'duplicate'), (A1, 'table')], **GONE), B1.replace('_0', '_9'), f'judgements_V:{NAME["A"]}x'
    parked, src_ = 'judgements_V:J0098+0098', f'V/23MHz:{NAME["B"]}'
    e = [(LABEL, B1, RULING, 'duplicate'), (LABEL, A1, RULING, 'duplicate'), (LABEL, A2, RULING), (LABEL, OFF, RULING), (LABEL, typo, RULING, 'duplicate'),
         (LABEL, off, RULING), (LABEL, parked, RULING), (LABEL, src_, RULING), ('Q1', 'nothing', RULING)]
    with labeled(S, judgements_V=line(NAME['A'], 'real') + line('J0098+0098', 'real') + line('J0098+0098', '', act='retract')):
        ok, why, g = gate(S, W, e)
        past = gate(S, W, [e[0]] + [SR.Past(x) for x in e[1:]])
    want = {A1: 'the cause found for this loss is table, the entry records duplicate', A2: 'the new version still shows it',
            OFF: 'the new version still shows it', typo: SR.NOTHING, off: SR.NOTHING, src_: SR.NOTHING,
            parked: 'no label "real" of that name would lose its page row'}
    check('the entries that approve nothing: the switch passes, each named with the reason, another run\'s not', ok and why is None
          and [x for x in g.lines if x.startswith('approval')] == [f'approval {k} ({RULING}) is unused: {want[k]}' for k in sorted(want)]
          and g.record['unused_approvals'] == sorted(want) and 'history' not in '\n'.join(g.lines), (why, g.lines))
    check('... those that match nothing served, neither a detection nor a label', g.record['unmatched_approvals'] == sorted([typo, off, src_]), g.record)
    got = SR.judge(*(SR.read_state(x) for x in (S, W)), lambda *a: ('table', ''), SR.RULES, SR.approvals(e, LABEL), [])
    check('... for these the dry form refuses, and names them', (lambda x: x[0].startswith(
        f'served removals against {S}: the dry form REFUSES: 4 entries of {SR.APPROVALS} match nothing: ') and x[1:] == got.lines + ['more']
        and all(k in x[0] for k in (typo, off, src_, f'judgements_V:J0098+0098')) and A1 not in x[0] and 'SERVED_REMOVALS_HISTORY' in x[0])(
            SR.dry_form(got, ['more'], S)), SR.dry_form(got, ['more'], S)[0])
    both = SR.dry_form(got._replace(faults=['a fault']), [], S)[0]
    check('... beside what the switch refuses for', 'the switch REFUSES: 1 losses without' in both and '\nthe dry form REFUSES: 4 entries' in both, both)
    check('the same entries as history: a count, no name; one of them still passes its loss', past[0] and past[1] is None
          and [x for x in past[2].lines if 'approval' in x or 'history' in x] == ['7 entries of earlier rulings stand as history; 0 of them are used here']
          and past[2].record['unused_approvals'] == past[2].record['unmatched_approvals'] == [], (past[1], past[2].lines))
    ok, why, g = gate(S, W, [SR.Past(e[0])])
    check('... and is counted', ok and why is None and losses(W)[B1]['rule'] == 'approved by name'
          and '1 entries of earlier rulings stand as history; 1 of them are used here' in g.lines, (why, g.lines))
    for bad, words in (([('VD_1', RULING)], 'is not (run label'), ([(LABEL, 'VD_1', '')], 'is not (run label'), ([('', 'VD_1', RULING)], 'is not (run label'),
                       (['VD_1'], 'is not (run label'), ([(LABEL, 'VD_1', RULING, 'table', 'x')], 'is not (run label'),
                       ([('OTHER', 'VD_1', 'AWAITING-GREGG-ANSWER')], 'is not (run label'),
                       ([('OTHER', 'judgements_V:J1', RULING, 'table')], 'names a label, which has no cause to check'),
                       ([(LABEL, 'VD_1', RULING), ('Run_' + LABEL, 'VD_1', RULING)], 'is approved twice')):
        ok, why, _ = gate(S, version(**GONE), bad)
        check(f'the entries {bad!r}: refused at every run\'s switch', ok is None and words in (why or ''), why)
    ok, why, _ = gate(S, version(**GONE), label='')
    check('no run label: refused', ok is None and 'no run label' in (why or ''), why)
    with labeled(S, judgements_V=line(NAME['B'], 'real')):
        ok, why, _ = gate(S, version(lose=[B1], judged=[(B1, 'table')], **GONE), [('Run_' + LABEL, f'judgements_V:{NAME["B"]}', RULING)], label='Run_' + LABEL)
    check('\'Run_P3SX\' and \'P3SX\' are one run', ok and why is None, why)
    # the files
    import hashlib
    d = f'{TMP}/approvals'

    def entries(text, sha=None):
        write(f'{d}/a.csv', text)
        try:
            return SR.file_entries((('a.csv', sha or hashlib.sha256(text.encode()).hexdigest()),), d)
        except Refusal as e:
            return str(e)
    got = (entries('run,key,ruling\nR,k,R-1\n'), entries('run,key,ruling,cause\nR,k,R-1,table\n'), entries('run,key,ruling,item,cause\nR,k,R-1,2,size\n'))
    check('a file of approvals in each of its three forms', got == ([('R', 'k', 'R-1')], [('R', 'k', 'R-1', 'table')], [('R', 'k', 'R-1', 'size')]), got)
    for text, sha, words in (('run,key,ruling\nR,k,R-1\n', '0' * 64, 'the file changed without its pin'), ('run,key\nR,k\n', None, 'columns'),
                             ('run,key,ruling\nR,k\n', None, 'row 2'), ('run,key,ruling\nR,,R-1\n', None, 'row 2')):
        got = entries(text, sha)
        check(f'a file {text!r}: refused ({words})', isinstance(got, str) and words in got and 'APPROVED_SERVED_REMOVALS_FILES' in got, got)
    try:
        got = SR.file_entries((('none.csv', 'x'),), d)
    except Refusal as e:
        got = str(e)
    check('a file that is absent: refused', 'unreadable' in got, got)


def test_samples():
    """A fixed sample (the stratified pages: page ids drawn once) keeps what it names."""
    q = {'queue_p3s3_V.txt': [f'{NAME[k]}_05h_2030-01-01_23MHz' for k in 'ABC'] + [f'{NAME["C"]}_05h_2030-01-01_27MHz'],
         'queue_p3s3_I.txt': [f'{NAME["E"]}_05h_2030-01-01_23MHz'], 'queue_strat_V.txt': [f'{NAME["A"]}_05h_2030-01-01_23MHz', 'J0099+0099_05h_2030-01-01_Red']}
    S = served('sample', sources=MAIN, queues=q, removed=None)
    renamed = [src('A', (A1, A2), name='J0001+0009')] + MAIN[1:]
    newq = {**q, 'queue_p3s3_V.txt': ['J0001+0009_05h_2030-01-01_23MHz'] + q['queue_p3s3_V.txt'][1:]}
    ok, why, _ = gate(S, version(judged=None, sources=renamed, queues=newq))
    check('a sample that still names what it named, a source of it renamed: passed', ok and why is None, why)
    ok, why, _ = gate(S, version(judged=None, queues={**q, 'queue_strat_V.txt': q['queue_strat_V.txt'][:1]}))
    check('a sample that lost an entry: refused, named', ok is None and '  queue_strat_V.txt, a fixed sample, no longer names J0099+0099 (Red)' in (why or '')
          and '1 losses without' in why, why)
    write(f'{S}/judgements/queue_strat_I.txt', 'J0001_Red\n')
    ok, why, _ = gate(S, version(judged=None, queues=q))
    check('a queue id not <J-name>_<LST>_<date>_<band>: refused, named', ok is None and "names 'J0001_Red'" in (why or ''), why)


def test_files():
    """What is compared must be there: the served version whole, the columns of every file."""
    S, W = served(), version(**GONE)
    for f, text, words in ((f'{V}/23MHz_sources_survivors.csv', 'rank,identity_id\nr0,x\n', 'has no column source_id'),
                           ('master_catalog.csv', 'id\nVD_1\n', 'master_catalog.csv has no column cand_id')):
        X = version(**GONE)
        write(f'{X}/{f}', text)
        ok, why, _ = gate(S, X)
        check(f'a new {f} without its columns: refused, named', ok is None and words in (why or ''), why)
    ok, why, _ = gate(None, W, U=f'{TMP}/no_U')
    check('no served version, U does not exist (a first publish): passes', ok and 'does not exist: a first publish' in ok, (ok, why))
    os.symlink(f'{TMP}/nowhere', f'{TMP}/U_dangling')
    for what, U in (('a directory', S), ('a dangling link', f'{TMP}/U_dangling')):
        ok, why, _ = gate(None, W, U=U)
        check(f'no served version, U {what}: refused', ok is None and f'{U} exists but serves no version' in (why or ''), why)
    for i, (gone, words) in enumerate(((['master_catalog.csv'], 'holds no master_catalog.csv - '), (['selected_all.csv'], 'holds no selected_all.csv - '),
                                       ([I], f'holds no {I} - '), (['master_catalog.csv', V, I], f'holds no master_catalog.csv, {V}, {I} - '))):
        X = served(f'part{i}')
        for x in gone:
            shutil.rmtree(f'{X}/{x}') if os.path.isdir(f'{X}/{x}') else os.remove(f'{X}/{x}')
        ok, why, _ = gate(X, W)
        check(f'a served version without {gone}: refused, never "nothing of it served"', ok is None and words in (why or '')
              and 'a served version is compared whole' in why, why)
    ok, why, _ = gate(served('empty', sources=[]), W)
    check('a served version without a source in any catalog: refused (a wrong path)', ok is None and 'holds no source in any catalog' in (why or ''), why)
    write(f'{TMP}/file', 'a file\n')
    ok, why, _ = gate(f'{TMP}/file', W)
    check('a served version that is not a directory: refused', ok is None and 'is not a directory' in (why or ''), why)
    X = version(**GONE)
    shutil.rmtree(f'{X}/{I}')
    ok, why, _ = gate(S, X)
    check('a new version without a catalog shows none of it: a loss of each detection, refused', ok is None and all(
        f'  I {NAME["E"]}: {c} (23MHz): {SR.UNEXPLAINED}' in (why or '') for c in (E1, E2)) and '2 losses without' in why, why)


def test_compare():
    """compare, the report by source that the 10-minute audit and the way back read."""
    S = SR.read_state(served('same', sources=MAIN, queues=None, removed=None))

    def of(sources, **kw):
        return SR.compare(S, SR.read_state(version(judged=None, sources=sources, **kw)))
    rest = MAIN[2:]
    got = of(rest + [src('A', (A1, B1), name='N1'), src('A', (A2,), name='N2'), src('A', (OFF,), name='N3')])
    check('a source split, two merged, one new: none lost, each said', (got['sources'], got['kept'], got['added_sources'], got['rows']) == ([], 5, 1, {})
          and f'V/23MHz:{NAME["A"]}: split, its detections are served under 2 names now: N1 ({A1}); N2 ({A2})' in got['notes']
          and f'V/23MHz:{NAME["B"]}: served as N1 now' in got['notes']
          and f'V/23MHz:N1: holds detections of 2 served sources: {NAME["A"]}, {NAME["B"]}' in got['notes'], got)
    got = of(rest + [src('A', (A1,)), src('B', (OFF,))])
    check('a detection on no source, and a name that holds another detection: both sources lost, with what is off the pages and why',
          [(x['key'], x['unshown'], x['members_gone'], x['why']) for x in got['sources']] == [
              (f'V/23MHz:{NAME["A"]}', [A2], [], f'still in the catalog, in no V source of 23MHz: {A2} (its others: {NAME["A"]})'),
              (f'V/23MHz:{NAME["B"]}', [B1], [], f'still in the catalog, in no V source of 23MHz: {B1}; the new source of its name holds {OFF}')]
          and [(x['queue'], x['key'], x['unnamed']) for x in got['queues']] == [], got)
    got = of(None, lose=[A1, B1])
    check('rows gone: a source with a detection left is kept, a source without one is lost', set(got['rows']) == {A1, B1}
          and got['rows'][A1] == list(SR.ROW_FILES) and [(x['key'], x['members_gone']) for x in got['sources']] == [(f'V/23MHz:{NAME["B"]}', [B1])]
          and f'V/23MHz:{NAME["A"]}: kept, without 1 of its 2 members ({A1}: no longer in the catalog)' in got['notes']
          and [x['key'] for x in got['queues']] == [f'V/23MHz:{NAME["B"]}'], got)


def forked(fn):
    """The test under the former multiples rule ('production'), whose fork catalogs and multiples views it compares as any catalog; what the
    configured rule does to them is tests/test_retired_multiples.py's."""
    @functools.wraps(fn)
    def run():
        with setting('catalog_grouping', MULTIPLES_RULE='production'):
            fn()
    return run


def derive_run(d):
    """A work directory as the pass leaves it: the union, the singles tiers, the I fork's catalogs and raw queues;
    stale main catalogs and multiples views (the served version's, cloned) that the publish's views stage rebuilds."""
    write(f'{d}/source_catalogs/23MHz_sources_survivors.csv', 'source_id,band,stokes,identity_id,review_dir\n'
          'J1,23MHz,V,J1,x\nJ2,23MHz,V,J2,x\nJ3,23MHz,V,J3,x\nJ4,23MHz,I,J4,x\nJ1,23MHz,I,J1,x\nJ11,23MHz,I,J11,x\n')
    write(f'{d}/source_catalogs/Red_sources_survivors.csv', 'source_id,band,stokes,identity_id,review_dir\n'
          'J5,Red,I,J5,x\n')
    for K, band, rows in (('V_wb', '23MHz', [('J1', 'VD_1'), ('J1', 'VD_2')]),
                          ('V_sb', '23MHz', [('J2', 'VD_3'), ('J11', 'VD_11')]), ('I_wb', '23MHz', [('J4', 'ID_4')]),
                          ('I_sb', 'Red', [('J5', 'ID_5')]),
                          ('I_fsb', '23MHz', [('J6', 'ID_6'), ('J7', 'ID_7')]), ('I_fsb', 'Full', [('J10', 'ID_10')]),
                          ('I_fwb', 'Full', [('J8', 'ID_8')]), ('V_fsb', '23MHz', [('J9', 'VD_9')])):
        sids = sorted({sid for sid, _ in rows})
        write(f'{d}/source_catalogs_{K}/{band}_sources_survivors.csv', 'source_id,band,identity_id,best_cand_id,'
              'best_date,review_dir\n' + ''.join(f'{x},{band},{x},,,y\n' for x in sids))
        write(f'{d}/source_catalogs_{K}/{band}_source_members.csv', 'source_id,band,cand_id\n'
              + ''.join(f'{x},{band},{c}\n' for x, c in rows))
    write(f'{d}/judgements/queue_p3s3_I_fsb_raw.txt', '# a header\nJ6_05h_2025-01-01_23MHz\nJ10_05h_2025-01-01_Full\n')
    write(f'{d}/judgements/queue_p3s3_I_fwb_raw.txt', 'J8_05h_2025-01-01_Full\n\n')
    # the tier queues the pass wrote (the views stage sections them and p3s3_stokes_queue.py merges them)
    write(f'{d}/judgements/queue_p3s3_V_wb.txt', '# queue_name: V_wb\nJ1_05h_2025-01-01_23MHz\n')
    write(f'{d}/judgements/queue_p3s3_V_sb.txt',
          '# queue_name: V_sb\nJ2_05h_2025-01-01_23MHz\nJ1_06h_2025-01-02_23MHz\n')
    write(f'{d}/judgements/queue_p3s3_I_wb.txt', 'J4_05h_2025-01-01_23MHz\n')
    write(f'{d}/source_catalogs_V/23MHz_sources_survivors.csv', 'source_id,identity_id\nJ1,J1\nJ2,J2\nJ3,J3\n')
    write(f'{d}/source_catalogs_V/Full_sources_survivors.csv', 'source_id,identity_id\nJ77,J77\n')  # a band gone
    write(f'{d}/views/source_catalogs_V_multi/23MHz_sources_survivors.csv', 'source_id\nJ9\n')
    write(f'{d}/views/source_catalogs_I_multi/23MHz_sources_survivors.csv', 'source_id\nJ6\nJ7\n')
    return d


def build(R, B, prune=True):
    """The publish's views stage's builders (views, queues) run on a copy B of R, as in a snapshot (``prune``)."""
    from exopipe.phase3.lib.serve import queues, views
    shutil.copytree(R, B)
    pruned = {}
    for ST in ('V', 'I'):
        pruned[ST] = views.deep_stokes_view(B, ST, prune=prune)['pruned']
        try:
            _, keep, _ = queues.deep_multi_queue(B, ST)
        except Refusal:
            continue                              # V: no fork raw queue, the page refused (G3), its view as it was
        pruned[f'{ST}_multi'] = views.deep_multi_view(B, ST, keep, prune=prune)['pruned']
    return pruned


@forked
def test_derived_views():
    """The dry form's derivation (the views code's read-only mode) against the same code writing a copy (parity), what
    it changes, and the snapshot's prune of the band files a view no longer writes."""
    R = derive_run(f'{TMP}/d/R')
    before = {os.path.join(dp, f): open(os.path.join(dp, f)).read() for dp, _, fs in os.walk(R) for f in fs}
    pruned = build(R, f'{TMP}/d/B')
    built = {k: (v['identity'], v['members']) for k, v in SR.read_state(f'{TMP}/d/B')['sources'].items()}
    st = SR.read_state(R, derive=True)
    der = {k: (v['identity'], v['members']) for k, v in st['sources'].items()}
    check('derived_views: the views stage\'s own code writing a copy serves exactly the derived sources, identities '
          'and members (the main catalogs from the union by Stokes and singles tier, the I multiples view from the '
          'fork catalogs by the fork raw queues - of two files of one name the later path wins - and the V multiples '
          'view, without a raw queue, as the run holds it)', built == der
          and sorted(k for k in der if k[0] == 'I_multi') == [('I_multi', '23MHz', 'J6'), ('I_multi', 'Full', 'J8')]
          and ('V_multi', '23MHz', 'J9') in der
          and ('V', '23MHz', 'J3') not in der and ('V', '23MHz', 'J11') not in der   # J11: a union row of Stokes I only
          and ('V', 'Full', 'J77') not in der and der[('V', '23MHz', 'J1')] == ('J1', frozenset({'VD_1', 'VD_2'})),
          (sorted(set(built) ^ set(der)), [k for k in set(built) & set(der) if built[k] != der[k]]))
    after = {os.path.join(dp, f): open(os.path.join(dp, f)).read() for dp, _, fs in os.walk(R) for f in fs}
    check('the derivation writes nothing (the read-only mode)', before == after, sorted(set(before) ^ set(after)))
    check('the snapshot\'s views prune the band file the view no longer writes (and only it)',
          pruned == {'V': ['Full_sources_survivors.csv'], 'I': [], 'I_multi': []}, pruned)
    build(R, f'{TMP}/d/B2', prune=False)
    check('without the prune (in place, as production) the vanished band would still be served',
          ('V', 'Full', 'J77') in SR.read_state(f'{TMP}/d/B2')['sources'])
    q = st['queues']
    check('derived queues: queue_p3s3_<S>.txt every id of the tier queues, queue_p3s3_I_multi.txt the fork raw '
          'queues\'; no V multiples queue derived (no raw queue: as the run holds it)',
          q['queue_p3s3_V.txt'] == {('J1', '23MHz'): ['J1_05h_2025-01-01_23MHz', 'J1_06h_2025-01-02_23MHz'],
                                    ('J2', '23MHz'): ['J2_05h_2025-01-01_23MHz']}
          and q['queue_p3s3_I.txt'] == {('J4', '23MHz'): ['J4_05h_2025-01-01_23MHz']}
          and set(q['queue_p3s3_I_multi.txt']) == {('J6', '23MHz'), ('J10', 'Full'), ('J8', 'Full')}
          and 'queue_p3s3_V_multi.txt' not in q, q)
    check('the derived multiples queue equals the one the views code writes',
          SR.read_state(f'{TMP}/d/B')['queues']['queue_p3s3_I_multi.txt'] == q['queue_p3s3_I_multi.txt'])
    # the served version serves J3 and J7 (its views built when a tier and the raw queue held them); the work directory
    # holds those stale views: read as it is, nothing is lost; derived, J3 and J7 are
    S = served_run(f'{TMP}/d/S', rows=[],
                   sources=[('source_catalogs_V', '23MHz', x, x, []) for x in ('J1', 'J2', 'J3')]
                   + [('views/source_catalogs_I_multi', '23MHz', x, x, []) for x in ('J6', 'J7')],
                   queues={'queue_p3s3_V.txt': ['J1_05h_2025-01-01_23MHz', 'J3_05h_2025-01-01_23MHz']})
    write(f'{R}/judgements/queue_p3s3_V.txt', 'J1_05h_2025-01-01_23MHz\nJ3_05h_2025-01-01_23MHz\n')   # stale
    plain = SR.compare(SR.read_state(S), SR.read_state(R))
    dry = SR.compare(SR.read_state(S), SR.read_state(R, derive=True))
    check('the dry form counts what the seal will: the work directory\'s stale views and queue lose nothing, the '
          'derived ones lose J3 (no longer in a singles tier nor its queues) and J7 (in no fork raw queue)',
          not plain['sources']
          and not plain['queues'] and sorted(x['key'] for x in dry['sources']) == ['I_multi/23MHz:J7', 'V/23MHz:J3']
          and [(x['queue'], x['key']) for x in dry['queues']] == [('queue_p3s3_V.txt', 'V/23MHz:J3')],
          (plain, dry['sources'], dry['queues']))
    write(f'{R}/judgements/queue_p3s3_I_fwb_raw.txt', 'J8_Full\n')
    why = None
    try:
        SR.read_state(R, derive=True)
    except Refusal as e:
        why = str(e)
    check('a fork raw queue id not <J-name>_<LST>_<date>_<band>: the views code fails on it, refused, named',
          why and "the views stage's code fails on" in why and 'ValueError' in why, why)
    write(f'{R}/judgements/queue_p3s3_I_fwb_raw.txt', 'J8_05h_2025-01-01_Full\n')
    write(f'{R}/judgements/queue_p3s3_I_sb.txt', 'J4_Red\n')
    why = None
    try:
        SR.read_state(R, derive=True)
    except Refusal as e:
        why = str(e)
    check('a tier queue id not <J-name>_<LST>_<date>_<band>: the derived queue refused, named',
          why and "the derived queue_p3s3_I.txt names 'J4_Red'" in why, why)
    os.remove(f'{R}/judgements/queue_p3s3_I_sb.txt')
    write(f'{R}/source_catalogs/Red_sources_survivors.csv', 'source_id,band\nJ5,Red\n')
    why = None
    try:
        SR.read_state(R, derive=True)
    except Refusal as e:
        why = str(e)
    check('a union file without a stokes column: refused (G2, as the views stage)', why and 'G2 deep union' in why, why)


@forked
def test_views_round3():
    """R3-3: the read-only views create no directory. R3-4: a view directory whose real path lies outside the snapshot
    run (a link into the served version) is neither written nor pruned - refused, the other side untouched; a link
    inside the run is the run's own. R3-7: of two fork files of one name the later decides, an empty one too - the
    earlier file's rows are not served (derived and written alike)."""
    from exopipe.phase3.lib.serve import queues, views
    R = derive_run(f'{TMP}/r3/R')
    for sub in ('source_catalogs_V', 'source_catalogs_I', 'views'):
        shutil.rmtree(f'{R}/{sub}', ignore_errors=True)
    dirs = lambda: sorted(os.path.relpath(dp, R) for dp, _, _ in os.walk(R))
    before = dirs()
    SR.read_state(R, derive=True)
    _q, keep, _s = queues.deep_multi_queue(R, 'I', write=False)
    views.deep_stokes_view(R, 'V', write=False, prune=True)
    views.deep_multi_view(R, 'I', keep, write=False, prune=True)
    check('R3-3: the read-only views (write=False) create no directory, the prune asked or not', dirs() == before
          and not os.path.exists(f'{R}/source_catalogs_V') and not os.path.exists(f'{R}/views'),
          sorted(set(dirs()) ^ set(before)))
    # R3-4: the snapshot B's view directories are links to the served side O
    O = f'{TMP}/r3/O'
    write(f'{O}/multi/Old_sources_survivors.csv', 'source_id\nJold\n')
    write(f'{O}/stokes/Old_sources_survivors.csv', 'source_id\nJold\n')
    snap = lambda: {os.path.join(dp, f): open(os.path.join(dp, f)).read() for dp, _, fs in os.walk(O) for f in fs}
    o0 = snap()
    B = f'{TMP}/r3/B'
    shutil.copytree(R, B)
    os.makedirs(f'{B}/views')
    os.symlink(f'{O}/multi', f'{B}/views/source_catalogs_I_multi')
    os.symlink(f'{O}/stokes', f'{B}/source_catalogs_V')
    _q, keep, _s = queues.deep_multi_queue(B, 'I', write=False)
    out = {}
    for name, fn in (('multi', lambda: views.deep_multi_view(B, 'I', keep, prune=True)),
                     ('stokes', lambda: views.deep_stokes_view(B, 'V', prune=True)),
                     ('prune', lambda: views._prune(f'{B}/views/source_catalogs_I_multi', set(), ('*',), B))):
        try:
            fn()
            out[name] = None
        except Refusal as e:
            out[name] = str(e)
    check('R3-4: a snapshot view directory linked outside the run: the multiples view, the Stokes view and the prune '
          'each refuse, nothing written or removed on the other side', all(
              out[k] and 'lies outside the run' in out[k] and 'REFUSED' in out[k] for k in out) and snap() == o0,
          (out, sorted(snap())))
    I = f'{TMP}/r3/I'
    shutil.copytree(R, I)
    os.makedirs(f'{I}/elsewhere_in_run/multi')
    os.makedirs(f'{I}/views')
    os.symlink(f'{I}/elsewhere_in_run/multi', f'{I}/views/source_catalogs_I_multi')
    write(f'{I}/elsewhere_in_run/multi/Gone_sources_survivors.csv', 'source_id\nJgone\n')
    v = views.deep_multi_view(I, 'I', keep, prune=True)
    check('R3-4: a view directory linked inside the run is its own: written and pruned',
          v['pruned'] == ['Gone_sources_survivors.csv']
          and os.path.exists(f'{I}/elsewhere_in_run/multi/23MHz_sources_survivors.csv'), v)
    # R3-7: I_fsb/Red holds J20 (queued), the later I_fwb/Red only J21 (not queued): the later, empty, decides
    E = f'{TMP}/r3/E'
    shutil.copytree(R, E)
    write(f'{E}/source_catalogs_I_fsb/Red_sources_survivors.csv', 'source_id,band,identity_id,best_cand_id,best_date,'
          'review_dir\nJ20,Red,J20,,,y\n')
    write(f'{E}/source_catalogs_I_fsb/Red_source_members.csv', 'source_id,band,cand_id\nJ20,Red,ID_20\n')
    write(f'{E}/source_catalogs_I_fwb/Red_sources_survivors.csv', 'source_id,band,identity_id,best_cand_id,best_date,'
          'review_dir\nJ21,Red,J21,,,y\n')
    write(f'{E}/judgements/queue_p3s3_I_fsb_raw.txt', 'J6_05h_2025-01-01_23MHz\nJ20_05h_2025-01-01_Red\n')
    der = SR.read_state(E, derive=True)['sources']
    pruned = build(E, f'{TMP}/r3/EB')
    built = SR.read_state(f'{TMP}/r3/EB')['sources']
    check('R3-7: an empty later fork file of a name overrides the earlier one: no Red source in the I multiples view, '
          'derived or written (the written file removed)', not [k for k in der if k[:2] == ('I_multi', 'Red')]
          and not [k for k in built if k[:2] == ('I_multi', 'Red')]
          and not os.path.exists(f'{TMP}/r3/EB/views/source_catalogs_I_multi/Red_sources_survivors.csv')
          and ('I_multi', '23MHz', 'J6') in der, (sorted(k for k in der if k[0] == 'I_multi'), pruned))
    build(E, f'{TMP}/r3/EP', prune=False)              # in place (no prune): the view itself removes the earlier file
    check('R3-7: ... without the prune too (the view removes the file the earlier fork file wrote)',
          not os.path.exists(f'{TMP}/r3/EP/views/source_catalogs_I_multi/Red_sources_survivors.csv')
          and not [k for k in SR.read_state(f'{TMP}/r3/EP')['sources'] if k[:2] == ('I_multi', 'Red')])
    # N3 (round 4): a view file that is a link (to the served side) is never copied through - the deep Stokes view (in a
    # snapshot and in place), the multiples view and the sub-LST Stokes view refuse; the file the link names untouched
    L = f'{TMP}/r3/L'
    shutil.copytree(R, L)
    write(f'{L}/source_catalogs/23MHz_pages_index_V.csv', 'source_id,band,review_dir\n')
    write(f'{L}/source_catalogs/23MHz_pages_index_I_fsb.csv', 'source_id,band,review_dir\n')
    M = f'{TMP}/r3/M'                                  # a sub-LST run: one tier's members file, nothing else
    M2 = f'{TMP}/r3/M2'                                # a sub-LST run: its union's page index, nothing else
    write(f'{M2}/source_catalogs/23MHz_pages_index_V.csv', 'source_id,band,review_dir\n')
    write(f'{M}/source_catalogs_V_{views._S().SUBLST_TIERS[0]}/23MHz_source_members.csv', 'source_id,band,cand_id\n')
    for name in ('V.csv', 'I.csv', 'members.csv', 'V2.csv'):
        write(f'{O}/idx/{name}', 'served\n')
    for target, at in (('V.csv', f'{L}/source_catalogs_V/23MHz_pages_index_V.csv'),
                       ('I.csv', f'{L}/views/source_catalogs_I_multi/23MHz_pages_index_I_fsb.csv'),
                       ('members.csv', f'{M}/source_catalogs_V/23MHz_source_members.csv'),
                       ('V2.csv', f'{M2}/source_catalogs_V/23MHz_pages_index_V.csv')):
        os.makedirs(os.path.dirname(at), exist_ok=True)
        os.symlink(f'{O}/idx/{target}', at)
    o1 = snap()
    _q, keep_l, _s = queues.deep_multi_queue(L, 'I', write=False)
    out = {}
    for name, fn in (('stokes', lambda: views.deep_stokes_view(L, 'V', prune=True)),
                     ('stokes in place', lambda: views.deep_stokes_view(L, 'V')),
                     ('multi', lambda: views.deep_multi_view(L, 'I', keep_l, prune=True)),
                     ('sub-LST', lambda: views.sublst_stokes_view(M, 'V')),
                     ('sub-LST index', lambda: views.sublst_stokes_view(M2, 'V'))):
        try:
            fn()
            out[name] = None
        except Refusal as e:
            out[name] = str(e)
    check('N3: a view file that is a link: each view refuses before the copy, naming it; the file it names untouched',
          all(v and v.startswith(('view file ' + L + '/', 'view file ' + M + '/', 'view file ' + M2 + '/'))
              and 'is a link (to ' in v and 'nothing copied, REFUSED' in v for v in out.values()) and len(out) == 5
          and 'source_members.csv' in out['sub-LST'] and 'pages_index_V.csv' in out['sub-LST index'] and snap() == o1,
          (out, snap()))


@forked
def test_dry_form():
    """deep.removals_describe: the work directory, its views derived, against the served version; the same words as the gate."""
    from exopipe.phase3.lib.serve import deep, versions
    S = served_run(f'{TMP}/x/S', rows=['VD_1', 'VD_2', 'VD_3'], sources=[(V, '23MHz', 'J1', 'J1', ['VD_1', 'VD_2']), (V, '23MHz', 'J2', 'J2', ['VD_3'])],
                   queues={'queue_p3s3_V.txt': ['J1_05h_2025-01-01_23MHz']})
    W, off = derive_run(f'{TMP}/x/W'), 'J2_05h_2025-01-01_23MHz\n'
    for name in SR.ROW_FILES:
        shutil.copy(f'{S}/{name}', W)
    was = versions.served, versions.work_path
    versions.served, versions.work_path = (lambda U: types.SimpleNamespace(run=S)), (lambda U: W)
    dry = lambda U='U', label=LABEL: deep.removals_describe(U, label)                                       # noqa: E731
    try:
        passed = dry()
        check('nothing lost: the switch passes', passed == [f'  served removals against {S}: the switch passes this check'], passed)
        with setting('catalog_conform', APPROVED_SERVED_REMOVALS=(('P3SY', 'judgements_V:J1', RULING, 'table'),)):
            bad = dry()
        check('an entry of another form: refused', len(bad) == 1 and 'WOULD REFUSE THE SWITCH - catalog_conform' in bad[0], bad)
        for hist, want in (((), False), (('R-X', RULING), True)):
            with setting('catalog_conform', APPROVED_SERVED_REMOVALS=((LABEL, 'VD_9', RULING, 'table'),)), setting('serve', SERVED_REMOVALS_HISTORY=hist):
                got = dry()
            check('an entry that matches nothing: ' + ('as history no word' if want else 'the dry form refuses, named'), (
                got[0] == passed[0] and not any('VD_9' in x for x in got)) if want else
                  'the dry form REFUSES: 1 entries' in got[0] and 'match nothing: VD_9. ' in got[0] and 'the switch' not in got[0], got)
        for t in ('wb', 'sb'):
            write(f'{W}/judgements/queue_p3s3_V_{t}.txt', off)
        got = '\n'.join(dry())
        check('a source that the derived queue no longer names: refused, named', 'the switch REFUSES: 2 losses without' in got
              and '  V J1: VD_1 (23MHz): ' in got and 'V: 2 detections lost; 1 page rows disappear, 0 stay' in got, got)
        versions.work_path = lambda U: f'{TMP}/x/none'
        check('no work directory: not compared, said', dry() == [f'  served removals: not compared (no work directory {TMP}/x/none)'], dry())
        os.remove(f'{S}/master_catalog.csv')
        check('a served version without its catalog: refused', 'WOULD REFUSE THE SWITCH' in dry()[0] and 'holds no master_catalog.csv' in dry()[0], dry())
        versions.served = lambda U: None
        broken, first = dry(S), dry(f'{TMP}/x/no_U')
        check('no served version: refused where U exists, not compared at a first publish', f'{S} exists but serves no version' in broken[0]
              and first == [f'  served removals: not compared ({TMP}/x/no_U does not exist: a first publish)'], (broken, first))
    finally:
        versions.served, versions.work_path = was


@forked
def test_views_stage_prunes_in_a_snapshot():
    """deep.views_stage asks the views to prune the band files they no longer write in a snapshot version (marker
    False, the publish) and never in place (marker True: a parity mirror, as production's heredocs leave them)."""
    from exopipe.phase3.core.record import Run
    from exopipe.phase3.lib.serve import common, deep, flow, queues, register, scripts, views
    U = f'{TMP}/vs/U'
    os.makedirs(U)
    got = []

    def view(*a, **k):
        got.append((a[1], 'multi' if len(a) > 2 else 'single', k.get('prune')))
        return {'rows': 0, 'dir': U, 'review_dir_changed': [], 'pruned': []}
    stubs = [(flow, 'excl_note', lambda u, tier=None: None), (views, 'deep_merge_current', lambda U: (True, 'current')),
             (register, 'set_hold', lambda U, text: ('hold', True)), (views, 'deep_stokes_view', view),
             (views, 'deep_multi_view', view), (common, 'has_j_line', lambda p: True),
             (scripts, 'run', lambda *a, **k: types.SimpleNamespace(ok=True, tail=[], reason=None)),
             (queues, 'deep_multi_queue', lambda U, ST: (f'{U}/q.txt', set(), []))]
    old = [(o, k, getattr(o, k)) for o, k, _ in stubs]
    for o, k, v in stubs:
        setattr(o, k, v)
    plan = types.SimpleNamespace(U=U, U_src=U, parity=False, label='T', log_path=f'{U}/log', run_name='Run_T', retired=[],
                                 pages=[types.SimpleNamespace(kind='single', stokes='V', key='V'),
                                        types.SimpleNamespace(kind='multi', stokes='I', key='I_multi')])
    try:
        for marker in (False, True):
            deep.views_stage(Run('serve', ['test'], f'{TMP}/vs/rec', CFG, config_sections=None), plan,
                             {'refused': {}}, marker=marker)
    finally:
        for o, k, v in old:
            setattr(o, k, v)
    check('the views stage: a snapshot prunes (each view), in place never', got == [
        ('V', 'single', True), ('I', 'multi', True), ('V', 'single', False), ('I', 'multi', False)], got)


def test_views_stage_without_a_fork():
    """MULTIPLES_RULE 'production' without a fork raw queue: each multiples page is refused (G3) as before; a parity mirror
    (production's products, in place) likewise, under the one rule too. What a publish does under the one rule:
    tests/test_retired_multiples.py."""
    from exopipe.phase3.core.record import Run
    from exopipe.phase3.lib.serve import deep, flow, mirror, register, scripts, views
    U = f'{TMP}/or/snapshot/Run_T'
    for ST in ('V', 'I'):                   # the served multiples chain, cloned; no fork raw queue, no fork set
        write(f'{U}/views/source_catalogs_{ST}_multi/23MHz_sources_survivors.csv',
              'source_id,band,review_dir\nJ9,23MHz,x\n')
        write(f'{U}/judgements/queue_p3s3_{ST}_multi.txt', f'# queue_name: {ST}_multi\nJ9_05h_2025-01-01_23MHz\n')
    stubs = [(flow, 'excl_note', lambda u, tier=None: None),
             (views, 'deep_merge_current', lambda U: (True, 'current')),
             (register, 'set_hold', lambda U, text: ('hold', True)),
             (mirror, 'build', lambda src, dst: {'copied': [], 'linked': 0}),
             (scripts, 'run', lambda *a, **k: types.SimpleNamespace(ok=True, tail=[], reason=None))]
    old = [(o, k, getattr(o, k)) for o, k, _ in stubs] + [(CFG.catalog_grouping, 'MULTIPLES_RULE',
                                                           CFG.catalog_grouping.MULTIPLES_RULE)]
    for o, k, v in stubs:
        setattr(o, k, v)
    pages = [types.SimpleNamespace(kind='multi', stokes=S, key=f'{S}_multi', family='review') for S in ('V', 'I')]
    res = {}
    try:
        for rule, parity in (('one-rule', True), ('production', False)):
            CFG.catalog_grouping.MULTIPLES_RULE = rule
            state = {'refused': {}}
            p = types.SimpleNamespace(U=U, U_src=U, parity=parity, label='T', log_path=f'{TMP}/or/log', run_name='Run_T',
                                      pages=pages, retired=[])
            u = deep.views_stage(Run('serve', ['test'], f'{TMP}/or/rec_{rule}_{parity}', CFG, config_sections=None),
                                 p, state, marker=parity)
            res[(rule, parity)] = (u.status, u.reason or '', dict(state['refused']),
                                   os.path.isdir(f'{U}/views/source_catalogs_V_multi'))
    finally:
        for o, k, v in old:
            setattr(o, k, v)
    for key, what in ((('one-rule', True), 'a parity mirror under the one rule'),
                      (('production', False), 'MULTIPLES_RULE production')):
        st, why, refused, there = res[key]
        check(f'R3-2: {what}: without a fork raw queue each multiples page is refused (G3) as before, its view kept',
              st != 'refused' and set(refused) == {'V_multi', 'I_multi'} and there
              and all('G3 deep multiples need the fork' in v for v in refused.values()), res[key])


LIST = '# a deep transient list, as published\n# columns:\nsource_id,stokes,identity_id,band,ra_deg,dec_deg,best_snr\n'


def test_labels_on_deep_rows():
    """page_labels.labels of a deep run: its catalogs (journals.deep_catalogs), and the positions of the published transient
    lists for labels that store none (journals.deep_positions)."""
    from exopipe.phase3.lib.serve import journals, page_labels as PL
    R = f'{TMP}/dl/Run_P3SX'
    n = iter(range(1, 99))

    def cat(sub, *rr, run=R):
        write(f'{run}/{sub}/23MHz_sources_survivors.csv', WHERE + ''.join(
            f'r,{name},{name},x,23MHz,{ra},{dec},60.0,8.0,VD_05h_2030-01-01_23MHz_{next(n):04d}\n' for name, ra, dec in rr))

    def labels(*rr, page_='V'):
        """{row: {label: [journal]}} and [(name, label, True with a position)] of the journal's records ``rr``"""
        shutil.rmtree(f'{R}/judgements_{page_}', ignore_errors=True)
        write(f'{R}/judgements_{page_}/judgements.jsonl', ''.join(json.dumps(dict(
            action='classify', scope='source', source_id=sid, judge_confidence=c, **k)) + '\n' for sid, c, k in rr))
        got, on = PL.labels(R, journals.deep_catalogs, journals.deep_positions), {}
        shutil.rmtree(f'{R}/judgements_{page_}')
        for x in got:
            if x.row:
                on.setdefault(f'{x.stokes} {x.row}', {}).setdefault(x.verdict, []).append(
                    x.journal + (f', stored as {x.name}' if x.name != x.row else '') + ('' if x.one else ', one of several possible rows'))
        return on, [(x.stokes, x.name, x.verdict, x.beside is not None) for x in got if not x.row]
    cat('source_catalogs_V', ('J1000+1000', 150.0, 10.0), ('J1100+1000', 165.0, 10.0))
    cat('source_catalogs_V_fsb', ('J1200+1000', 180.0, 10.0))
    cat('source_catalogs_V_fwb', ('J1300+1000', 195.0, 10.0))
    cat('views/source_catalogs_V_multi', ('J1400+1000', 210.0, 10.0))
    cat('source_catalogs_I', ('J1500+1000', 225.0, 10.0))
    at = lambda ra, dec=10.001: dict(src_ra=str(ra), src_dec=str(dec))                                    # noqa: E731
    for name, ra, row in (('main', 150, 'J1000+1000'), ('fork, subbands', 180, 'J1200+1000'), ('fork, wide bands', 195, 'J1300+1000'),
                          ('multiples view', 210, 'J1400+1000')):
        got = labels(('J0001+0001', 'real', at(ra)))
        check(f'deep labels: one stored under an older name, at a row of the {name} catalog', got == (
            {f'V {row}': {'real': ['judgements_V, stored as J0001+0001']}}, []), got)
    got = labels(('J0001+0001', 'real', at(225)))
    check('... at a row of the other Stokes: on none', got == ({}, [('V', 'J0001+0001', 'real', True)]), got)
    # the lists: the newest that has the name in the label's Stokes, and there the band of the largest |S/N|
    write(f'{R}/TRANSIENT_LIST_P3SX_20300101T0000.csv', LIST + 'J0001+0001,V,J0001+0001,23MHz,210.0,10.0,9.0\n'
          'J0002+0002,V,J0002+0002,23MHz,165.0,10.0,9.0\nJ1000+1000,V,J1000+1000,23MHz,165.0,10.0,9.0\n')
    write(f'{R}/TRANSIENT_LIST_P3SX_20300102T0000.csv', LIST + 'J0001+0001,I,J0001+0001,23MHz,165.0,10.0,99.0\n'
          'J0001+0001,V,J0001+0001,27MHz,180.0,10.0,7.0\nJ0009+0009,V,J0001+0001,23MHz,150.0,10.0,-8.0\n'
          'J0001+0001,V,J0009+0009,23MHz,195.0,10.0,20.0\nJ0003+0003,V,,23MHz,195.0,10.0,7.0\n')
    write(f'{R}/TRANSIENT_LIST_P3SX_latest.csv', LIST + 'J0001+0001,V,J0001+0001,23MHz,165.0,10.0,9.0\n')
    got = labels(('J0001+0001', 'real', {}), ('J0002+0002', 'FP', {}), ('J0003+0003', 'lean-real', dict(src_ra='', src_dec=None)))
    check('deep labels without a position: that of their row in the newest list that names it, by its page name, its band of the largest '
          '|S/N|, else in an older list', got == ({'V J1000+1000': {'real': ['judgements_V, stored as J0001+0001']},
                                                   'V J1100+1000': {'FP': ['judgements_V, stored as J0002+0002']},
                                                   'V J1300+1000': {'lean-real': ['judgements_V, stored as J0003+0003']}}, []), got)
    recs = [json.dumps(dict(action=a, source_id=sid, **k)) for a, sid, k in (('classify', 'J1000+1000', {}), ('classify', 'J0001+0001', at(210)),
                                                                             ('retract', 'J0001+0001', {}), ('classify', 'J0001+0001', {}))]
    got = journals.deep_positions(R, 'V', recs, {'J1000+1000'})
    check('... one under its row\'s name, one with a position and a retraction are left as they are', got[:3] == recs[:3]
          and json.loads(got[3]) == dict(json.loads(recs[3]), src_ra='150.0', src_dec='10.0'), got)
    got = labels(('J0004+0004', 'real', {}), ('J0001+0001', 'FP', at(210)), ('J1000+1000', 'lean-real', {}))
    check('... in no list: on no row, without a position; a stored position stays, and so does a label under its row\'s name', got == (
        {'V J1400+1000': {'FP': ['judgements_V, stored as J0001+0001']}, 'V J1000+1000': {'lean-real': ['judgements_V']}},
        [('V', 'J0004+0004', 'real', False)]), got)
    got = labels(('J1000+1000', 'FP', {}), ('J0001+0001', 'real', {})), labels(('J0001+0001', 'real', {}), ('J1000+1000', 'FP', {}))
    check('... of two labels of one row the last given counts', [x[0] for x in got] == [
        {'V J1000+1000': {'real': ['judgements_V, stored as J0001+0001']}}, {'V J1000+1000': {'FP': ['judgements_V']}}], got)
    got = labels(('J0001+0001', 'probably-real', {}), page_='fpsample_V_20261022')
    check('... of a false-positive sample too', got == (
        {'V J1000+1000': {'probably-real': ['judgements_fpsample_V_20261022, stored as J0001+0001']}}, []), got)
    cat('source_catalogs_V', ('J1000+1000', 150.0, 10.0), ('J1000+1001', 150.0, 10.02))
    got = labels(('J0001+0001', 'real', at(150.0, 10.011)))
    check('... beside two rows: it counts for both, and says so', got == ({f'V J1000+{k}': {'real': [
        'judgements_V, stored as J0001+0001, one of several possible rows']} for k in (1000, 1001)}, []), got)
    # an earlier version of the run says on which detections it was given: the row that holds them now, far from its position
    cat('views/source_catalogs_V_multi', ('J0001+0001', 170.0, 12.0), run=f'{R}.prev_20291231T000000')
    member = 'source_id,band,cand_id,det_ra,det_dec,det_date\n{},23MHz,VD_05h_2030-01-01_23MHz_0077,{},10.0,2030-01-01\n'
    write(f'{R}.prev_20291231T000000/views/source_catalogs_V_multi/23MHz_source_members.csv', member.format('J0001+0001', 180.0))
    write(f'{R}/source_catalogs_V_fsb/23MHz_source_members.csv', member.format('J1200+1000', 180.0))
    got = labels(('J0001+0001', 'real', at(170.0, 12.0)))
    check('... given on detections that an earlier version names: the row that holds them now', got == (
        {'V J1200+1000': {'real': ['judgements_V, stored as J0001+0001']}}, []), got)


# the entries of the rulings before 2026-12-26, all of them history: how many per run, their ruling in the configuration itself, their files
ENTRIES = dict(P3S5=3486, SLSTB=2409)
SETTLED = ('R-GREGG-20261211-DEEP-PERHOUR-OPTION-B-APPROVED', *(f'approvals/{f}.csv' for f in (
    'elevation_exact_20261219', 'deep_table_removals_20261222', 'deep_v_size_limits_20261225', 'deep_table_removals_20261225',
    'deep_singles_accepted_20261225', 'tenmin_envelope_20261219', 'tenmin_search_tier_20261219', 'tenmin_row_line_20261219',
    'tenmin_elevation_exact_20261219', 'tenmin_items_20261222', 'tenmin_v_size_limits_20261225', 'tenmin_answers_20261225')))


def history_faults(past, names):
    """What is wrong with the list ``past`` of the entries that are history: a name that is no entry of ``names`` (the pinned files and the
    rulings of the entries that stand in the configuration), a settled one that it lacks. A new file is no fault."""
    return [f'{x}: no entry' for x in past if x not in names] + [f'{x}: settled, not in the list' for x in SETTLED if x not in past]


def test_config():
    """Every cause of both tiers names a key of the configuration that stands there with its ruling; the entries of the earlier rulings
    are read whole; nothing waits for an answer."""
    from exopipe.phase3.lib.catalog import conform_check as CC
    from exopipe.phase3.lib.serve import tenmin_removals as TR
    from exopipe.phase3.steps import serve
    c = CFG.catalog_conform
    keys = {k for rules in (SR.RULES, TR.RULES) for v in rules.values() for k in (v.values() if isinstance(v, dict) else [v])}
    bad = [k for k in sorted(keys) if not CFG.ruled(k) or not hasattr(getattr(CFG, k.split('.')[0]), k.split('.')[1])]
    check('every rule is in the configuration, with its ruling, but the one that is open with Gregg', bad == [OPEN] and len(keys) > 15, bad)
    check('... in a section that the serve step declares (its record holds the rule)', {k.split('.')[0] for k in keys} <= set(serve.CONFIG),
          sorted({k.split('.')[0] for k in keys} - set(serve.CONFIG)))
    check('the deep causes: every rule of the judge-again but the two that remove no served row, the three tests for single detections, the '
          'former chain', set(SR.RULES) == {*CC.JUDGE_AGAIN_ORDER, *SR.SINGLE_TESTS, SR.FORMER_CHAIN} - {'duplicate'}, sorted(SR.RULES))
    check('the size limits: of each Stokes its own', SR.RULES['size'] == dict(I='search_detect.SIZE_RULE', V='search_detect.SIZE_ENVELOPE_V')
          and TR.RULES['envelope'] == dict(I='search_sublst.SIZE_RULE_BY_LST', V='search_sublst.SIZE_ENVELOPE_V'), (SR.RULES['size'], TR.RULES['envelope']))
    every = SR.entries()
    past, pins = CFG.serve.SERVED_REMOVALS_HISTORY, (*c.APPROVED_SERVED_REMOVALS_FILES, *CFG.serve.SUBLST_REMOVALS_FILES)
    names = {*(f for f, _sha in pins), *(e[2] for e in c.APPROVED_SERVED_REMOVALS)}
    settled = [*(e for e in c.APPROVED_SERVED_REMOVALS if e[2] in SETTLED), *SR.file_entries([p for p in pins if p[0] in SETTLED])]
    n = {r: sum(SR.run_label(e[0]) == r for e in settled) for r in ('P3S5', SR.TENMIN)}
    check('the entries of earlier rulings: read, each file at its pin, each run\'s own', len(settled) == sum(n.values()) and n == ENTRIES
          and len(SR.approvals(settled, 'Run_P3S5')) == n['P3S5'] and len(SR.approvals(settled, SR.TENMIN)) == n[SR.TENMIN]
          and not SR.approvals(every, 'P3S6'), (len(settled), n))
    check('... each name of the history is an entry, and those settled by 2026-12-26 are history', not history_faults(past, names)
          and 'SERVED_REMOVALS_HISTORY' in CFG.serve.PROTECTED_KEYS, history_faults(past, names))
    check('... the check sees a name that is no entry and a settled file that the list lacks, and takes a new file for no fault', (
        history_faults((*past, 'approvals/none.csv'), names), history_faults([x for x in past if x != SETTLED[1]], names),
        history_faults(past, {*names, 'approvals/new.csv'})) == (['approvals/none.csv: no entry'], [f'{SETTLED[1]}: settled, not in the list'], []))
    count = lambda: [e for e in SR.entries() if not isinstance(e, SR.Past)]                                 # noqa: E731
    current = count()
    check('... every entry that the list does not name counts, and no other', current == [
        *(e for e in c.APPROVED_SERVED_REMOVALS if e[2] not in past), *SR.file_entries([p for p in pins if p[0] not in past])]
        and len(every) == len(c.APPROVED_SERVED_REMOVALS) + len(SR.file_entries(pins)), len(current))
    some = (SETTLED[0], SETTLED[1], SETTLED[-1])                              # the inline entries' ruling, a file of each tier
    with setting('serve', SERVED_REMOVALS_HISTORY=tuple(x for x in past if x not in some)):
        new = [e for e in count() if e not in current]
    check('... a ruling or a file that the list does not name has entries that count', len({e[2] in some for e in new}) == 2 and new == [
        *(e for e in c.APPROVED_SERVED_REMOVALS if e[2] in some), *SR.file_entries([p for p in pins if p[0] in some])], len(new))
    check('... changed only by a commit; no name of an answer that is awaited, no other list of approvals', {
        'APPROVED_SERVED_REMOVALS', 'APPROVED_SERVED_REMOVALS_FILES'} <= set(c.PROTECTED_KEYS) and 'SUBLST_REMOVALS_FILES' in CFG.serve.PROTECTED_KEYS
        and not [k for sec in (c, CFG.serve) for k in vars(sec) if 'REASON_CHECKED' in k or 'REMOVALS_RECORD' in k])
    d = os.path.join(REPO, 'exopipe/phase3/config/approvals')
    pinned = {os.path.basename(p) for p, _sha in (*c.APPROVED_SERVED_REMOVALS_FILES, *CFG.serve.SUBLST_REMOVALS_FILES)}
    check('every file of config/approvals that holds entries is pinned, and none waits for an answer', not [
        f for f in sorted(os.listdir(d)) if f not in pinned and open(os.path.join(d, f)).readline().startswith('run,key,ruling')]
        and not [f for f in os.listdir(d) if 'AWAITING' in open(os.path.join(d, f)).read()], sorted(set(os.listdir(d)) - pinned))


TESTS = [test_nothing_lost, test_followed, test_renumbered, test_each_cause, test_no_cause, test_real_labels, test_entries, test_samples, test_files, test_compare,
         test_dry_form, test_derived_views, test_views_round3, test_views_stage_prunes_in_a_snapshot, test_views_stage_without_a_fork,
         test_labels_on_deep_rows, test_config]


def main():
    shutil.rmtree(TMP, ignore_errors=True)
    try:
        for t in TESTS:
            t()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
