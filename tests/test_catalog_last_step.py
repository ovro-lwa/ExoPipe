#!/usr/bin/env python3
"""The last step of the multiples level (lib/catalog/grouping.py, THE LAST STEP; config catalog_grouping.SAME_WINDOW_LAST_BEAMS; not
ruled: Gregg has been asked and has not answered).

No data needed. Two sources made for it, per tier: group A in six windows, group B in one of them (another band) and in two later ones:
  - the joining case; one that fails only the fit of B's detections in the shared window (a); one that fails only the distance of the
    average positions (b); one that fails only the image rule (one image shows the two at two places);
  - the night of the shared window appended joins them; a run without a new detection never does.
On a synthetic sky, both tiers: no identity, approved group or group of the same-window step is broken; the levels before the step, and
with the key at None everything, are as without it; the order of the input does not matter; every join holds by a second calculation; an
appended night keeps every earlier group whole, changes no group it does not touch and leaves the earlier levels as without the step;
the state comes back from its file, and one made with another setting, or damaged, refuses.
On the real 10-minute detections within 1.5 deg of J1810+1744 (fixtures/grouping_J1810+1744_10min_I.csv, 2026-12-29): the known-source
test refuses the window 21h 2025-08-17 T05 without the step and passes with it.

Run: python3 tests/test_catalog_last_step.py
"""
import collections
import csv
import json
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for p in (HERE, os.path.dirname(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
from exopipe.phase3.config import CFG                                     # noqa: E402
from exopipe.phase3.lib.catalog import grouping as G                      # noqa: E402
from exopipe.phase3.lib.catalog import grouping_stage as GS               # noqa: E402
from exopipe.phase3.lib.catalog import known_source_windows as KW         # noqa: E402
from exopipe.phase3.lib.catalog import tests_grouping as TG               # noqa: E402
import test_catalog_same_window as SW                                     # noqa: E402  (sky, take, whole, two_places, differs, groups)
import test_known_source_windows as KS                                    # noqa: E402  (det_of, Set)

KEY = CFG.catalog_grouping
SEED = {'10min': 5, 'deep': 8}                                            # skies of SW.sky in which the step joins groups
REAL = os.path.join(HERE, 'fixtures', 'grouping_J1810+1744_10min_I.csv')
FAILS, N = [], [0]


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({str(detail)[:600]})'), flush=True)
    if not ok:
        FAILS.append(name)
    return ok


def last(beams):
    return KS.Set(SAME_WINDOW_LAST_BEAMS=beams)


def grouped(det, **kw):
    return G.group_catalog(det, det['tier'], 'I', run_label='t', **kw)


# ---- two groups made for it: (B in the shared window, B in its later windows), arcsec east of A
SHARED = {'10min': 400.0, 'deep': 450.0}
CASES = {'joins': (None, 600.0), 'fails only (a)': (600.0, 600.0), 'fails only (b)': (None, 850.0), 'fails only the image rule': (None, 600.0)}


def pair(tier, case):
    """(det, indices of A, indices of B) of one case, with 150 unrelated detections"""
    near, late = CASES[case]; near = SHARED[tier] if near is None else near; ra, de = 100.0, 40.0
    at = lambda x: (ra + x / 3600 / np.cos(np.radians(de)), de)
    image = 'image' in case; near -= 100.0 * image; west = -100.0     # A's place in the shared window (so the two are not one window-source)
    rows = [('06h', SW.NIGHTS[i], 0, b, *at(west if i == 5 else 0.0), 9.0) for i in range(6) for b in ('50MHz', '59MHz', '69MHz')]; a = len(rows)
    rows += [('06h', SW.NIGHTS[5], 0, '27MHz', *at(near), 9.0)] + [('06h', SW.NIGHTS[6 + k], 0, '69MHz', *at(late), 9.0) for k in (0, 1)]
    if image:                                             # the 69 MHz image of the shared window shows B too, 0.55 beam from A
        rows.append(('06h', SW.NIGHTS[5], 0, '69MHz', *at(west + 0.55 * SW.BEAM['69MHz'] * 3600), 5.0))
    b = len(rows); r = np.random.default_rng(1)
    rows += [('06h', SW.NIGHTS[int(r.integers(8))], int(r.integers(6)), SW.BANDS[int(r.integers(11))], 100 + r.uniform(-12, 12), r.uniform(5, 75),
              r.uniform(5, 7)) for _ in range(150)]
    return KS.det_of(rows, tier, 'I'), np.arange(a), np.arange(a, b)


def one(lab, *ix):
    return len(set(np.asarray(lab)[np.concatenate(ix)].tolist())) == 1


def beams_apart(det, a, b):
    """distance of the inverse-covariance means of two groups in beams (median FWHM) of the smaller"""
    m = [G.mean_position(*(det[k][np.asarray(x)] for k in ('ra', 'dec', 'C', 'snr')))[:2] for x in (a, b)]
    return float(np.hypot(*G.offset_en(*m[0], *m[1]))) / 60 / float(np.median(det['beam'][np.asarray(b)]))


def test_conditions(tier):
    for case in CASES:
        det, a, b = pair(tier, case); r = grouped(det); before = r.info['same_window']; apart = beams_apart(det, a, b)
        if not check(f'{tier}: {case} - before the step two groups, A and B, that share one window', one(before, a) and one(before, b)
                     and not one(before, a, b) and len(set(det['key'][a]) & set(det['key'][b])) == 1):
            continue
        check(f'{tier}: {case} - the two groups are {"one" if case == "joins" else "still two"} after it ({apart:.2f} beams apart)',
              one(r.multiples, a, b) == (case == 'joins') and one(r.multiples, a) and one(r.multiples, b)
              and (apart > 1) == (case == 'fails only (b)'), r.summary['last_step_rounds'])
        if case == 'fails only (b)':                      # nothing else keeps them apart
            with last(1.01 * apart):
                wide = one(grouped(det).multiples, a, b)
            with last(0.99 * apart):
                check(f'{tier}: {case} - a limit just above that distance joins them, one just below does not', wide
                      and not one(grouped(det).multiples, a, b))
        if 'image' in case:
            held = G._SameWindow.__call__
            try:
                G._SameWindow.__call__ = lambda self, M, k, l: True
                free = one(grouped(det).multiples, a, b)
            finally:
                G._SameWindow.__call__ = held
            check(f'{tier}: {case} - without that rule they would be one', free)


def test_new_unit(tier):
    """the night of the shared window last; and the step run on a state that holds the pair apart, without a new detection"""
    det, a, b = pair(tier, 'joins'); early = SW.take(det, np.nonzero(det['night'] != SW.NIGHTS[5])[0]); s = grouped(early)
    r = grouped(det, state=s.state)
    check(f'{tier}: append - the night of the shared window joins the two groups', r.summary['mode'] == 'incremental' and one(r.multiples, a, b))
    x = grouped(det); w = x.info['same_window']
    lab = G.group_fork(det, tier=tier, stokes='I', same_window=True, last_beams=1.0, frozen=x.identity, frozen_fork=x.info['approved'],
                       frozen_same_window=w, frozen_last=w)[1]
    check(f'{tier}: append - without a new detection no further pair joins', one(x.multiples, a, b) and G.same_partition(lab, w))


def joins_hold(det, r):
    """every group made of exactly two groups of the stage before meets the rule by a second calculation (the module's error of a
    group is that of its window-sources, here that of its detections: hence 4.2 errors for 4) -> (such groups, failures)"""
    before, bad, n = np.asarray(r.info['same_window']), [], 0
    for g in set(r.multiples.tolist()):
        parts = collections.defaultdict(list)
        for i in np.nonzero(r.multiples == g)[0].tolist():
            parts[int(before[i])].append(i)
        if len(parts) != 2:
            continue
        n += 1; b, a = sorted(parts.values(), key=lambda v: (len(set(det['key'][v].tolist())), len(v)))
        shared = set(det['key'][a].tolist()) & set(det['key'][b].tolist()); far = 0.0
        ma = G.mean_position(*(det[k][np.array(a)] for k in ('ra', 'dec', 'C', 'snr')))[:2]
        A = np.linalg.inv(np.linalg.inv(det['C'][np.array(a)]).sum(0)) + KEY.STAGE_B_FLOOR_ARCSEC ** 2 * np.eye(2)
        for w in shared:                                  # the detections of B in that window as one place, with the smallest error of them
            v = np.array([i for i in b if det['key'][i] == w]); m = G.mean_position(*(det[k][v] for k in ('ra', 'dec', 'C', 'snr')))[:2]
            C = min(det['C'][v], key=np.linalg.det) + A; e = np.array([float(x) for x in G.offset_en(*ma, *m)])
            far = max(far, float(np.sqrt(e @ np.linalg.solve(C, e))))
        if not shared or beams_apart(det, a, b) > 1.0 or far > 4.2:
            bad.append((len(a), len(b), len(shared), round(beams_apart(det, a, b), 2), round(far, 1)))
    return n, bad


def test_sky(tier, d):
    det = SW.sky(tier, SEED[tier])
    with last(None):
        off = grouped(det); p0 = off.state.save(os.path.join(d, tier, 'off'))
    on = grouped(det); p1 = on.state.save(os.path.join(d, tier, 'on')); back = G.GroupingState.load(os.path.dirname(p1), tier, 'I')
    sh = grouped(SW.take(det, np.random.default_rng(5).permutation(len(det['ra']))))
    joined = off.summary['multiples_groups'] - on.summary['multiples_groups']; doc, doc0 = json.load(open(p1)), json.load(open(p0))
    check(f'{tier}: the step joins groups ({off.summary["multiples_groups"]} become {on.summary["multiples_groups"]}) and has ended', joined > 0
          and joined == sum(on.summary['last_step_rounds']) and on.summary['last_step_rounds'][-1] == 0, on.summary)
    check(f'{tier}: identities, approved groups and the groups before the step are those of a run without it', off.identity_id.tolist() ==
          on.identity_id.tolist() and off.state.approved == on.state.approved and G.same_partition(off.multiples, on.info['same_window'])
          and on.summary['same_window_groups'] == off.summary['multiples_groups'])
    check(f'{tier}: no identity, approved group or group of the same-window step is broken', all(SW.whole(x, on.multiples) for x in (
        on.identity, on.info['approved'], on.info['same_window'])))
    check(f'{tier}: no group holds one image at two places', SW.two_places(det, on.multiples) == 0)
    n, bad = joins_hold(det, on)
    check(f'{tier}: {n} joins of two groups hold by a second calculation', n > 0 and not bad, bad)
    x, y = (dict(zip(r.cand_id.tolist(), zip(r.identity_id.tolist(), r.multiples_id.tolist()))) for r in (on, sh))
    check(f'{tier}: a shuffled input gives every detection the same IDs and the same groups before the step', x == y
          and on.state.same_window == sh.state.same_window)
    check(f'{tier}: key None - nothing of the step in the labels, the summary or the state', 'same_window' not in off.info and off.state.last_beams
          is None and not [k for k in list(off.summary) + list(doc0) if 'last_step' in k or k in ('same_window', 'same_window_groups')]
          and doc0['format'] == 'exopipe3-grouping-state-3')
    check(f'{tier}: the state comes back from its file as it was, under a format name of its own', doc['format'] == 'exopipe3-grouping-state-4'
          and (back.assign, back.approved, back.same_window, back.last_beams) == (on.state.assign, on.state.approved, on.state.same_window, 1.0))
    return det, off, on, p1


def refusal(fn):
    try:
        fn()
        return ''
    except (G.GroupingRefused, GS.StageRefusal) as e:
        return str(e)


def test_grouped_again(tier, det, d):
    """the state from which appended nights are grouped once more (GroupingState.again) goes through its file with the fields of the last
    step, and every group that is what it was keeps its ID"""
    night, dr = np.asarray(det['night']), os.path.join(d, tier, 'again')
    e = grouped(SW.take(det, np.nonzero(night != SW.NIGHTS[-1])[0])); full = grouped(det, state=e.state); st = e.state
    st.again, st.next_seq = {c: list(x[:2]) for c, x in full.state.assign.items()}, dict(full.state.next_seq)
    doc = json.load(open(st.save(dr))); back = G.GroupingState.load(dr, tier, 'I')
    check(f'{tier}: a state that is grouped again keeps the earlier IDs and the fields of the last step in its file', doc['format'] ==
          'exopipe3-grouping-state-4' and back.again == st.again and len(back.again) == len(det['ra']) and
          (back.approved, back.same_window, back.last_beams) == (st.approved, st.same_window, 1.0))
    w = sorted(set(np.asarray(det['key'])[night == SW.NIGHTS[-1]].tolist()))[0]                      # one window of the night left out
    r = grouped(SW.take(det, np.nonzero(np.asarray(det['key']) != w)[0]), state=back, mode='incremental')
    of = [collections.defaultdict(set), collections.defaultdict(set)]
    for g, x in zip(of, (full, r)):
        for c, i in zip(x.cand_id.tolist(), x.multiples_id.tolist()):
            g[i].add(c)
    id_of = {frozenset(m): i for i, m in of[0].items()}; kept = [(i, id_of[frozenset(m)]) for i, m in of[1].items() if frozenset(m) in id_of]
    new = [i for i, _ in kept if i not in e.state.ids]
    check(f'{tier}: grouped again without one window - the {len(kept)} groups that are what they were keep their IDs ({len(new)} of them began with '
          f'the night), no ID names other detections', new and all(i == j for i, j in kept) and
          not [i for i, m in of[1].items() if i in of[0] and not m & of[0][i]], [x for x in kept if x[0] != x[1]][:3])


class Few:
    """components for _last_pass alone: {component: {window: unit}}, and u of a unit for a component (99: not admitted)"""

    def __init__(self, comps, u):
        self.n, self.u = len(comps), u; self.slots = [{w: [j] for w, j in c.items()} for c in comps]
        self.mem = [set(c.values()) for c in comps]; self.cnt = np.array([len(m) for m in self.mem])
        self.lab = np.array([k for _, k in sorted((j, k) for k, m in enumerate(self.mem) for j in m)])

    def evaluate(self, j, ks, prof, rho):
        return np.array([1e9]), np.array([self.u.get((j, int(ks[0])), 99.0)])

    def remove(self, j):
        self.mem[self.lab[j]].discard(j)

    def add(self, j, k):
        self.lab[j] = k; self.mem[k].add(j)


def few(comps, u, inv):
    M, real = Few(comps, u), G._positions; ra = 100.0 + np.arange(M.n) / 3600.0
    G._positions = lambda *a: (ra, np.full(M.n, 40.0), np.full(M.n, 10.0))                          # all within a beam of each other
    try:
        n = G._last_pass(M, None, np.asarray(inv), None, 0.5, 4.0, None, 1.0, lambda M, k, l: True)
    finally:
        G._positions = real
    return n, [set(np.nonzero(M.lab == k)[0].tolist()) for k in range(M.n)]


def test_order():
    """which of two components joins the other, and which pair goes first"""
    two = [{'w0': 0, 'w1': 1}, {'w0': 2, 'w2': 3}]                         # equal in window-sources; only one of the two fits the other
    a, b = few(two, {(0, 1): 1.0}, [0, 1, 2, 3, 3]), few(two, {(2, 0): 1.0}, [0, 1, 2, 3, 3])
    check('order: of two groups with equally many window-sources the one with fewer detections joins the other', a == (1, [set(), {0, 1, 2, 3}])
          and b == (0, [{0, 1}, {2, 3}]), (a, b))
    a, b = few(two, {(2, 0): 1.0}, [0, 1, 2, 3]), few(two, {(0, 1): 1.0}, [0, 1, 2, 3])
    check('order: with equally many detections, too, the one whose first detection comes later', a == (1, [{0, 1, 2, 3}, set()]) and b[0] == 0, (a, b))
    three = [{'w0': 0, 'w3': 1, 'w4': 2}, {'w0': 3, 'w1': 4}, {'w1': 5, 'w5': 6, 'w6': 7}]   # the middle one fits both outer ones
    a, b = (few(three, {(3, 0): x, (4, 2): 4.0 - x}, range(8)) for x in (1.0, 3.0))
    check('order: a group that fits two joins the one it fits best', a == (1, [{0, 1, 2, 3, 4}, set(), {5, 6, 7}])
          and b == (1, [{0, 1, 2}, set(), {3, 4, 5, 6, 7}]), (a, b))


def test_append(tier, det, off, on):
    late = det['night'] == SW.NIGHTS[-1]; early = SW.take(det, np.nonzero(~late)[0]); new = set(det['cand_id'][late].tolist())
    with last(None):
        e0 = grouped(early); a0 = grouped(det, state=e0.state)
    e1 = grouped(early); a1 = grouped(det, state=e1.state); same = grouped(early, state=e1.state, mode='incremental')
    aud = grouped(det, state=e1.state, mode='audit', partition=a1.state); re1 = grouped(det, state=a0.state, mode='regroup')
    check(f'{tier}: append - identities, approved groups and the groups before the step are those of an append without it', a1.summary['mode'] ==
          'incremental' and a0.identity_id.tolist() == a1.identity_id.tolist() and a0.state.approved == a1.state.approved
          and G.same_partition(a0.multiples, a1.info['same_window']))
    g1, g2 = SW.groups(e1.cand_id, e1.multiples_id), SW.groups(a1.cand_id, a1.multiples_id); of = {c: g for g in g2 for c in g}
    step = e0.summary['multiples_groups'] - e1.summary['multiples_groups']
    check(f'{tier}: append - every group of the earlier nights stays whole ({step} joins of the step among them)', step > 0
          and all(len({of[c] for c in g}) == 1 for g in g1))
    check(f'{tier}: append - a group without a detection of the new night is exactly a group of the earlier nights',
          all(g in g1 for g in g2 if not g & new))
    check(f'{tier}: append - no approved group is broken, no image is held at two places', SW.whole(a0.info['approved'], a1.multiples)
          and SW.two_places(det, a1.multiples) == 0)
    check(f'{tier}: a run without a new detection changes nothing', same.multiples_id.tolist() == e1.multiples_id.tolist()
          and same.state.same_window == e1.state.same_window and same.events == [])
    print(f'  {tier}: {SW.differs(a0, off)} of {len(det["ra"])} detections are in another group after the append than in the all-nights run '
          f'without the step, {SW.differs(a1, on)} with it', flush=True)
    check(f'{tier}: an audit run takes over the partition with the groups of every stage', G.same_partition(aud.multiples, a1.multiples)
          and aud.state.same_window == a1.state.same_window and aud.summary['last_step_rounds'] == a1.summary['last_step_rounds'])
    r = [refusal(lambda: grouped(det, state=e0.state)), refusal(lambda: grouped(det, state=e1.state, mode='audit', partition=a0.state))]
    with last(None):
        r.append(refusal(lambda: grouped(det, state=e1.state))); re0 = grouped(det, state=a1.state, mode='regroup')
    with last(0.5):
        r.append(refusal(lambda: grouped(det, state=e1.state)))
    check(f'{tier}: a state or partition made without the step, with it, or with another limit REFUSES where the key says otherwise',
          all(SW.ANEW[tier] in x and 'SAME_WINDOW_LAST_BEAMS' in x for x in r), r)
    check(f'{tier}: a regroup changes the setting both ways and gives the all-nights groups', G.same_partition(re1.multiples, on.multiples)
          and G.same_partition(re0.multiples, off.multiples) and re0.state.same_window is None)


def test_stage(tier, det, d):
    """the group stage with the step: products and state of an appended night pass their content tests"""
    st = os.path.join(d, tier, 'stage')

    def run(x, name, new):
        return GS.run_group(x, tier, 'I', os.path.join(st, name), os.path.join(st, 'state'), name, dict(master_catalog=None), new_state=new,
                            group_mode=None if new else 'incremental', check=lambda pp: TG.failures(pp, tier, 'I', None))
    run(SW.take(det, np.nonzero(det['night'] != SW.NIGHTS[-1])[0]), 'early', True); pp, summ, res = run(det, 'night', False)
    bad = TG.failures(pp, tier, 'I', None) + TG.state_failures(GS.state_path(os.path.join(st, 'state'), tier, 'I'), tier, 'I', pp['detections'])
    check(f'{tier}: the group stage - an appended night passes the content tests of products and state', not bad and res.state.last_beams == 1.0
          and summ['counts']['multiples'] == len(set(res.multiples_id[res.multiple].tolist())), bad[:3])


def test_damaged_state(tier, d, path):
    doc = json.load(open(path)); g = doc['same_window']; c = sorted(g); q = os.path.join(d, tier, 'bad'); os.makedirs(q)
    far = next(x for x in c if doc['assign'][x][1] != doc['assign'][c[0]][1]); many = collections.Counter(doc['approved'].values())
    k = next(x for x in c if many[doc['approved'][x]] > 1)
    for what, change in (('a detection without its group before the step', lambda x: x['same_window'].pop(c[0])),
                         ('a group before the step in two final groups', lambda x: x['same_window'].__setitem__(far, g[c[0]])),
                         ('an approved group in two groups before the step', lambda x: x['same_window'].__setitem__(k, 10 ** 6)),
                         ('no groups before the step', lambda x: x.pop('same_window')), ('no limit', lambda x: x.pop('last_step_beams')),
                         ('another rule of the step', lambda x: x.__setitem__('last_step_rule', 'x'))):
        bad = json.loads(json.dumps(doc)); change(bad)
        with open(os.path.join(q, os.path.basename(path)), 'w') as f:
            json.dump(bad, f)
        r = refusal(lambda: G.GroupingState.load(q, tier, 'I')); check(f'{tier}: a state with {what} REFUSES', 'REFUSING' in r, r)


def test_key():
    check('config: the limit is one beam', KEY.SAME_WINDOW_LAST_BEAMS == 1.0)
    runs = lambda: [G.last_step_beams(t, S) for t in ('10min', 'deep') for S in 'IV']
    a = runs()
    with KS.Set(SAME_WINDOW_AFTER=()):
        b = runs()
    with last(None):
        c = runs()
    check('config: the step runs exactly where the same-window step runs', (a, b, c) == ([1.0, None, 1.0, None], [None] * 4, [None] * 4), (a, b, c))
    for x in (0, -1.0, True, '1', float('inf'), float('nan')):
        with last(x):
            r = refusal(runs)
        check(f'config: the limit {x!r} REFUSES', 'SAME_WINDOW_LAST_BEAMS' in r, r)


def test_j1810():
    with open(REAL, newline='') as f:
        rows = list(csv.DictReader(f))
    col = {k: np.array([x[k] for x in rows]) for k in rows[0]}; det = {k: v if k in ('cand_id', 'key', 'band') else v.astype(float) for k, v in col.items()}
    det.update(tier='10min', stokes='I', frame_generation='fixture', lst=np.array([k[:3] for k in col['key']]), night=np.array([k[4:14] for k in col['key']]),
               ra_raw=det['ra'], dec_raw=det['dec'], sig=G.detection_sigma(det['stat'], det['sys'], '10min'))
    det['el'], det['q'] = G.elevation_pa(det, '10min'); det['C'] = G.covariance(det, '10min'); out = []
    for beams in (None, 1.0):
        with last(beams):
            r = grouped(det); rec = KW.measure(det, r.multiples_id, '10min', 'I', 'batch'); out.append((rec['windows'], KW.failures(rec), r))
    (n0, bad, off), (n1, good, on) = out
    check(f'J1810+1744, {len(rows)} real detections: of {n0} windows 21h 2025-08-17 T05 REFUSES without the step, none with it', n0 == n1 > 0
          and len(bad) == 1 and all(x in bad[0] for x in ('J1810+1744', 'LST 21h', '2025-08-17', 'window T05')) and good == [], (n0, bad, n1, good))
    check('J1810+1744: the step makes one join there and breaks no group', on.summary['last_step_rounds'] == [1, 0] and SW.whole(off.multiples, on.multiples))


def main():
    d = tempfile.mkdtemp(prefix='exopipe3_last_step_')
    try:
        test_key()
        test_order()
        for tier in ('10min', 'deep'):
            test_conditions(tier)
            test_new_unit(tier)
            det, off, on, path = test_sky(tier, d)
            test_append(tier, det, off, on)
            test_grouped_again(tier, det, d)
            test_stage(tier, det, d)
        test_damaged_state(tier, d, path)
        test_j1810()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
