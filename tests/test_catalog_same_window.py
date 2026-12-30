#!/usr/bin/env python3
"""The same-window step of the multiples level (lib/catalog/grouping.py; config catalog_grouping.SAME_WINDOW_AFTER: RULED
2026-12-25, Gregg: "yes to all"; on for Stokes I of both tiers).

On a synthetic sky (no data needed; both tiers): with the key off nothing of the step is in the labels, the summary or the saved
state; with it on the approved level under it is exactly the one of key off, no approved group is broken, no group gains two
detections of one image more than half a beam apart, the result does not depend on the order of the input; a night appended to a
state keeps every earlier group whole, changes no group it does not touch and leaves the approved level exactly as without the
step; its difference from the all-nights run is counted; a state made with the other setting refuses and names 'regroup'
(deep: the production key of the all-nights pass, ANEW); a
damaged state refuses. Where the site's data are mounted: J0409+4640 of 2024-12-23, eleven bands of one 10-minute window that the
approved level leaves in two groups, is one group (all detections of the 06h cells, same_window_detections_06h_20261225.npz).

Run: python3 tests/test_catalog_same_window.py
"""
import collections
import json
import os
import shutil
import sys
import tempfile

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
from exopipe.phase3.config import CFG                          # noqa: E402
from exopipe.phase3.lib.catalog import grouping as G           # noqa: E402
from exopipe.phase3.lib.catalog import grouping_stage as GS    # noqa: E402
from exopipe.phase3.lib.catalog import tests_grouping as TG    # noqa: E402

REAL = '/lustre/gh/main/phase3/refactor_analysis/grouping_20261026/same_window_detections_06h_20261225.npz'
KEY = CFG.catalog_grouping
BOTH = (('10min', 'I'), ('deep', 'I'))
# what a refused state's message names: the way to make it anew
ANEW = {'10min': "run mode 'regroup' first", 'deep': 'catalog:deep:rejudge'}
BEAM = {'27MHz': 0.55, '32MHz': 0.46, '36MHz': 0.41, '41MHz': 0.36, '46MHz': 0.32, '50MHz': 0.30, '59MHz': 0.25, '69MHz': 0.21,
        'Red': 0.40, 'Green': 0.29, 'Blue': 0.21}              # deg, the synthetic images' beams
BANDS = tuple(BEAM)
RULING = 'R-GREGG-20261225-YES-TO-ALL-AND-ASK-ABOUT-RULES-NOT-SOURCES-ONLY-LABELED-REAL-IS-ASKED'
NIGHTS = tuple('2025-03-%02d' % d for d in range(1, 9))
FAILS, N = [], [0]


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({str(detail)[:500]})'), flush=True)
    if not ok:
        FAILS.append(name)
    return ok


class Key:
    """SAME_WINDOW_AFTER for the duration of a with-block"""

    def __init__(self, value):
        self.value = value

    def __enter__(self):
        self.old = KEY.SAME_WINDOW_AFTER
        KEY.SAME_WINDOW_AFTER = self.value

    def __exit__(self, *a):
        KEY.SAME_WINDOW_AFTER = self.old


def refusal(fn):
    try:
        fn()
        return ''
    except G.GroupingRefused as e:
        return str(e)


def sky(tier, seed=3, nsrc=60, nnoise=300):
    """sources in several windows and bands with a shift per window that grows as 1/frequency^2 (so that the bands of one window
    can come apart), some with a second detection 0.55-0.8 beam away in the same image, and unrelated detections"""
    r = np.random.default_rng(seed); rows = []

    def add(L, n, t, b, ra, de, dx, dy, snr):
        stat = 0.42 * BEAM[b] * 3600 / snr
        rows.append((L, n, f'{L}|{n}T{t:02d}' if tier == '10min' else f'{L}|{n}', b,
                     ra + (dx + r.normal(0, stat)) / 3600 / np.cos(np.radians(de)), de + (dy + r.normal(0, stat)) / 3600, snr, stat))
    for s in range(nsrc):
        L = ('06h', '07h')[s % 2]; ra = (int(L[:2]) + r.uniform(0.1, 0.9)) * 15; de = r.uniform(15, 60)
        for _ in range(int(r.integers(2, 9))):
            n = NIGHTS[int(r.integers(len(NIGHTS)))]; t = int(r.integers(6)); wx, wy = r.normal(0, 60, 2); refr = r.normal(0, 160)
            for b in r.choice(BANDS, int(r.integers(2, 9)), replace=False).tolist():
                nu = {'Red': 32., 'Green': 50., 'Blue': 72.}.get(b) or float(b[:-3]); k = refr * (36. / nu) ** 2
                add(L, n, t, b, ra, de, wx + k, wy + 0.5 * k, r.uniform(6, 14))
                if r.random() < 0.12:
                    a = r.uniform(0, 2 * np.pi); q = r.uniform(0.55, 0.8) * BEAM[b] * 3600
                    add(L, n, t, b, ra, de, wx + k + q * np.cos(a), wy + 0.5 * k + q * np.sin(a), r.uniform(5, 6))
    for _ in range(nnoise):
        L = ('06h', '07h')[int(r.integers(2))]
        add(L, NIGHTS[int(r.integers(8))], int(r.integers(6)), BANDS[int(r.integers(11))], (int(L[:2]) + r.uniform(-0.5, 1.5)) * 15,
            r.uniform(5, 75), 0, 0, r.uniform(5, 7))
    c = list(zip(*rows)); n = len(rows); num = [np.array(c[k], float) for k in (4, 5, 6, 7)]
    d = dict(tier=tier, stokes='I', lst=np.array(c[0]), night=np.array(c[1]), key=np.array(c[2]), band=np.array(c[3]),
             ra=num[0] % 360, dec=num[1], snr=num[2], stat=num[3], sys=np.full(n, 40.0), fsig=np.full(n, 10.0), frame_shift=np.zeros(n),
             beam=np.array([BEAM[b] for b in c[3]]) * 60.0, frame_generation='synthetic',
             cand_id=np.array([f'{k.replace("|", "_")}_{b}_{j:05d}' for j, (k, b) in enumerate(zip(c[2], c[3]))]))
    d['ra_raw'], d['dec_raw'] = d['ra'].copy(), d['dec'].copy(); d['sig'] = G.detection_sigma(d['stat'], d['sys'], tier)
    d['el'], d['q'] = G.elevation_pa(d, tier); d['C'] = G.covariance(d, tier)
    return d


def take(det, ix):
    n = len(det['ra'])
    return {k: (v[ix] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in det.items()}


def groups(ids, lab):
    d = collections.defaultdict(set)
    for c, x in zip(np.asarray(ids).tolist(), np.asarray(lab).tolist()):
        d[x].add(c)
    return {frozenset(v) for v in d.values()}


def whole(fine, coarse):
    """every group of fine lies in one group of coarse"""
    fine, coarse = np.asarray(fine).tolist(), np.asarray(coarse).tolist()
    return len(set(zip(fine, coarse))) == len(set(fine))


def two_places(det, lab):
    """pairs of detections of one image (window, band) in one group more than half the smaller beam apart"""
    by = collections.defaultdict(list); n = 0
    r, d = np.radians(det['ra']), np.radians(det['dec']); V = np.c_[np.cos(d) * np.cos(r), np.cos(d) * np.sin(r), np.sin(d)]
    for j, x in enumerate(zip(np.asarray(lab).tolist(), det['key'].tolist(), det['band'].tolist())):
        by[x].append(j)
    for ii in by.values():
        for a, i in enumerate(ii):
            for j in ii[:a]:
                sep = np.degrees(2 * np.arcsin(min(1.0, np.linalg.norm(V[i] - V[j]) / 2))) * 60      # arcmin
                n += bool(sep > 0.5 * min(det['beam'][i], det['beam'][j]) + 1e-4)
    return n


def differs(a, b):
    """detections whose group is not the same set of detections in two results of the same input"""
    def sets(r):
        m = collections.defaultdict(list)
        for c, x in zip(r.cand_id.tolist(), r.multiples_id.tolist()):
            m[x].append(c)
        return {c: tuple(sorted(v)) for v in m.values() for c in v}
    a, b = sets(a), sets(b)
    return sum(a[c] != b[c] for c in a)


def test_key():
    check('config: the step is on for Stokes I of both tiers, as ruled', tuple(KEY.SAME_WINDOW_AFTER) == BOTH, KEY.SAME_WINDOW_AFTER)
    r = CFG.ruled('catalog_grouping.SAME_WINDOW_AFTER')
    check('config: the key is a ruled one and names the ruling of 2026-12-25', RULING in str(r), r)
    with Key(()):
        check('key off: no tier and Stokes runs it', not any(G.same_window_after(t, S) for t in G.TIERS for S in 'IV'))
    with Key(BOTH):
        check('key on for Stokes I: Stokes V does not run it', [G.same_window_after(t, S) for t in ('10min', 'deep') for S in 'IV']
              == [True, False, True, False])
    for bad in ((('deep', 'V'),), (('10min', 'Q'),)):
        with Key(bad):
            r = refusal(lambda: G.same_window_after('10min', 'I'))
            check(f'a key that names {bad[0]} REFUSES (no multiples level)', 'SAME_WINDOW_AFTER' in r, r)


def test_all_nights(tier, det, d):
    off = G.group_catalog(det, tier, 'I', run_label='all')
    p = off.state.save(os.path.join(d, tier, 'off')); doc = json.load(open(p))
    check(f'{tier}: key off - nothing of the step in the labels, the summary or the saved state', 'approved' not in off.info
          and not [k for k in list(off.summary) + list(doc) if 'same_window' in k or 'approved' in k] and off.state.approved is None
          and doc['format'] == 'exopipe3-grouping-state-2')
    with Key(BOTH):
        on = G.group_catalog(det, tier, 'I', run_label='all')
        perm = np.random.default_rng(5).permutation(len(det['ra']))
        sh = G.group_catalog(take(det, perm), tier, 'I', run_label='all')
        p = on.state.save(os.path.join(d, tier, 'on')); back = G.GroupingState.load(os.path.join(d, tier, 'on'), tier, 'I')
    joined = off.summary['multiples_groups'] - on.summary['multiples_groups']
    check(f'{tier}: key on - the step joins groups ({off.summary["multiples_groups"]} approved groups become '
          f'{on.summary["multiples_groups"]})', joined > 0 and joined == sum(on.summary['same_window_rounds']), on.summary)
    check(f'{tier}: key on - the identities and the approved level under the step are those of key off',
          off.identity_id.tolist() == on.identity_id.tolist() and G.same_partition(off.multiples, on.info['approved'])
          and on.summary['approved_groups'] == off.summary['multiples_groups'])
    check(f'{tier}: key on - no approved group is broken', whole(off.multiples, on.multiples))
    check(f'{tier}: key on - the step has ended (its last round joined nothing)', on.summary['same_window_rounds'][-1] == 0)
    held = G._SameWindow.__call__
    try:
        G._SameWindow.__call__ = lambda self, M, k, l: True
        free = G.group_fork(det, tier=tier, stokes='I', same_window=True)[1]
    finally:
        G._SameWindow.__call__ = held
    n = two_places(det, free)
    check(f'{tier}: key on - no group holds two detections of one image more than half a beam apart (without the rule: {n})',
          two_places(det, on.multiples) == 0 and (n > 0 or tier == '10min'), two_places(det, on.multiples))
    a, b = (dict(zip(r.cand_id.tolist(), zip(r.identity_id.tolist(), r.multiples_id.tolist()))) for r in (on, sh))
    check(f'{tier}: key on - a shuffled input gives every detection the same IDs and the same approved group',
          a == b and on.state.approved == sh.state.approved)
    check(f'{tier}: key on - the state comes back from its file as it was, under a format name of its own',
          back.approved == on.state.approved and back.assign == on.state.assign
          and json.load(open(p))['format'] == 'exopipe3-grouping-state-3')
    return off, on


def test_probability(tier, det, on):
    """the step joins at the multiples level's probability (0.85), not at the identities' (0.97)"""
    P, held = G.operating_point(tier, 'I'), G._merge_pass

    def strict(M, prof, p, *a, **k):
        may = a[4] if len(a) > 4 else k.get('may_share')
        return held(M, prof, p if may is None else P[0], *a, **k)
    try:
        G._merge_pass = strict
        lab = G.group_fork(det, tier=tier, stokes='I', same_window=True)[1]
    finally:
        G._merge_pass = held
    a, b = on.summary['multiples_groups'], len(set(lab[lab >= 0].tolist()))
    check(f'{tier}: the step joins at probability {P[1]}: {a} groups, {b} if it asked {P[0]} as the identities do', P[1] < P[0] and a < b,
          (P, a, b))


def test_image_rule():
    """_SameWindow by itself: two groups of two windows, one image each window; the second group's place in one window is 0.6 beam away"""
    for far in (None, 0, 1):
        ra = np.array([90.0, 90.0, 90.0, 90.0]); dec = np.full(4, 40.0); beam = np.full(4, 24.0)     # arcmin
        if far is not None:
            dec[2 + far] += 0.6 * beam[0] / 60.0
        may = G._SameWindow(dict(ra=ra, dec=dec, beam=beam), np.arange(4), np.array([0, 1, 0, 1]))
        M = type('M', (), dict(slots=[{0: {0}, 1: {1}}, {0: {2}, 1: {3}}]))
        check('the image rule looks at every shared window: ' + ('both groups at one place, they may join' if far is None else
              f'two places in the {("first", "second")[far]} of two windows, they may not join'),
              [may(M, 0, 1), may(M, 1, 0)] == [far is None] * 2)


def test_rejoin(tier, det, off):
    """an append that would bring two approved groups of one earlier group together again keeps them apart when they now hold two
    detections of one image more than half a beam apart"""
    lab = np.asarray(off.multiples); by = collections.defaultdict(list)
    for j, x in enumerate(zip(det['key'].tolist(), det['band'].tolist())):
        by[x].append(j)
    pair = next(((lab[i], lab[j]) for ii in by.values() for n, i in enumerate(ii) for j in ii[:n] if lab[i] != lab[j]
                 and two_places(take(det, np.array([i, j])), [0, 0])), None)
    if not check(f'{tier}: the sky has two approved groups with one image at two places', pair is not None):
        return
    one = lab.copy(); one[one == pair[0]] = pair[1]
    ident = np.asarray(off.identity)
    _i, final, info = G.group_fork(det, tier=tier, stokes='I', same_window=True, frozen=ident, frozen_fork=lab, frozen_same_window=one,
                                   return_info=True)
    a, b = (set(final[lab == x].tolist()) for x in pair)
    check(f'{tier}: append - an earlier group whose parts now hold one image at two places is not joined again ({two_places(det, one)} such '
          f'pair(s) if it were)', G.same_partition(info['approved'], lab) and len(a) == len(b) == 1 and a != b and two_places(det, final) == 0
          and info['same_window_forced'] == 0, (a, b, two_places(det, final), info['same_window_forced']))


def test_append(tier, det, d, off, on):
    late = det['night'] == NIGHTS[-1]; early = take(det, np.nonzero(~late)[0]); new = set(det['cand_id'][late].tolist())
    e0 = G.group_catalog(early, tier, 'I', run_label='early'); a0 = G.group_catalog(det, tier, 'I', state=e0.state, run_label='night')
    with Key(BOTH):
        e1 = G.group_catalog(early, tier, 'I', run_label='early'); a1 = G.group_catalog(det, tier, 'I', state=e1.state, run_label='night')
        same = G.group_catalog(early, tier, 'I', state=e1.state, run_label='nothing', mode='incremental')
        aud = G.group_catalog(det, tier, 'I', state=e1.state, run_label='audit', mode='audit', partition=a1.state)
        re1 = G.group_catalog(det, tier, 'I', state=a0.state, run_label='regroup', mode='regroup')
        r_on = refusal(lambda: G.group_catalog(det, tier, 'I', state=e0.state, run_label='x'))
        r_au = refusal(lambda: G.group_catalog(det, tier, 'I', state=e1.state, run_label='x', mode='audit', partition=a0.state))
    r_off = refusal(lambda: G.group_catalog(det, tier, 'I', state=e1.state, run_label='x'))
    re0 = G.group_catalog(det, tier, 'I', state=a1.state, run_label='regroup', mode='regroup')
    check(f'{tier}: append - identities and approved level are those of an append without the step',
          a1.summary['mode'] == 'incremental' and a0.identity_id.tolist() == a1.identity_id.tolist()
          and G.same_partition(a0.multiples, a1.info['approved']))
    check(f'{tier}: append - no approved group is broken, no image is held at two places', whole(a0.multiples, a1.multiples)
          and two_places(det, a1.multiples) == 0)
    g1, g2 = groups(e1.cand_id, e1.multiples_id), groups(a1.cand_id, a1.multiples_id)
    of = {c: g for g in g2 for c in g}; step = e0.summary['multiples_groups'] - e1.summary['multiples_groups']
    check(f'{tier}: append - every group of the earlier nights stays whole ({step} joins of the step among them)',
          step > 0 and all(len({of[c] for c in g}) == 1 for g in g1), sum(len({of[c] for c in g}) > 1 for g in g1))
    check(f'{tier}: append - a group without a detection of the new night is exactly a group of the earlier nights',
          all(g in g1 for g in g2 if not g & new), [sorted(g)[:3] for g in g2 if not g & new and g not in g1][:3])
    check(f'{tier}: a run without a new detection changes nothing', same.multiples_id.tolist() == e1.multiples_id.tolist()
          and same.state.approved == e1.state.approved and [e for e in same.events] == [])
    x0, x1 = differs(a0, off), differs(a1, on)
    print(f'  {tier}: {x0} of {len(det["ra"])} detections are in another group after the append than in the all-nights run without the '
          f'step, {x1} with it', flush=True)
    check(f'{tier}: an audit run takes over the partition with its approved level', G.same_partition(aud.multiples, a1.multiples)
          and G.same_partition(aud.info['approved'], a1.info['approved']) and aud.state.approved == a1.state.approved)
    check(f'{tier}: key on - a state or an audit partition made without the step REFUSES and names what makes it anew',
          ANEW[tier] in r_on and ANEW[tier] in r_au and 'SAME_WINDOW_AFTER' in r_on and 'the partition given' in r_au, (r_on, r_au))
    check(f'{tier}: key off - a state made with the step REFUSES and names what makes it anew', ANEW[tier] in r_off, r_off)
    check(f'{tier}: a regroup changes the setting both ways and gives the all-nights groups',
          G.same_partition(re1.multiples, on.multiples)
          and G.same_partition(re0.multiples, off.multiples) and re0.state.approved is None and re1.state.approved is not None)


def test_stage(tier, det, d):
    """the group stage (grouping_stage.run_group) with the step: products and state pass their content tests, first run and append"""
    early = take(det, np.nonzero(det['night'] != NIGHTS[-1])[0]); st = os.path.join(d, tier, 'stage')

    def run(x, name, new):
        return GS.run_group(x, tier, 'I', os.path.join(st, name), os.path.join(st, 'state'), name, dict(master_catalog=None),
                            group_mode=None if new else 'incremental', new_state=new, check=lambda pp: TG.failures(pp, tier, 'I', None))
    with Key(BOTH):
        run(early, 'early', True); pp, summ, res = run(det, 'night', False)
        bad = TG.failures(pp, tier, 'I', None)
        bad += TG.state_failures(GS.state_path(os.path.join(st, 'state'), tier, 'I'), tier, 'I', pp['detections'])
        saved = G.GroupingState.load(os.path.join(st, 'state'), tier, 'I')
    check(f'{tier}: the group stage with the step - an appended night passes the content tests of products and state', not bad
          and saved.approved is not None and summ['counts']['multiples'] == len(set(res.multiples_id[res.multiple].tolist())), bad[:3])
    try:
        run(det, 'off', False); r = ''
    except (GS.StageRefusal, G.GroupingRefused) as e:
        r = str(e)
    check(f'{tier}: the group stage without the step REFUSES that state', ANEW[tier] in r, r)


def test_damaged_state(tier, d, on):
    p = os.path.join(d, tier, 'on', os.path.basename(on.state.path(d))); doc = json.load(open(p)); c = sorted(doc['approved'])
    by = collections.defaultdict(list)
    for x in c:
        by[doc['assign'][x][1]].append(x)
    far = next(v for k, v in by.items() if v[0] not in by[doc['assign'][c[0]][1]])[0]
    ident = collections.Counter(a[0] for a in doc['assign'].values()).most_common(1)[0][0]
    one = next(x for x in c if doc['assign'][x][0] == ident)
    for what, change in (('a detection without its approved group', lambda a: a.pop(c[0])),
                         ('an approved group in two final groups', lambda a: a.__setitem__(far, a[c[0]])),
                         ('an identity in two approved groups', lambda a: a.__setitem__(one, 10 ** 6)),
                         ('no approved groups', None)):
        bad = json.loads(json.dumps(doc)); q = os.path.join(d, tier, 'bad'); os.makedirs(q, exist_ok=True)
        if change is None:
            bad.pop('approved')
        else:
            change(bad['approved'])
        with open(os.path.join(q, os.path.basename(p)), 'w') as f:
            json.dump(bad, f)
        check(f'{tier}: a state with {what} REFUSES', 'approved-level' in refusal(lambda: G.GroupingState.load(q, tier, 'I')))


def test_j0409():
    if not os.path.exists(REAL):
        print(f'SKIP  J0409+4640 of 2024-12-23: {REAL} is not mounted here', flush=True)
        return
    with np.load(REAL) as z:
        det = {k: (z[k] if z[k].ndim else str(z[k])) for k in z.files}
    off = G.group_catalog(det, '10min', 'I', run_label='06h')
    with Key(BOTH):
        on = G.group_catalog(det, '10min', 'I', run_label='06h')
    near = np.hypot((det['ra'] - 62.49) * np.cos(np.radians(46.67)), det['dec'] - 46.67) < 0.2
    w = np.nonzero(near & (det['key'] == '06h|2024-12-23T02'))[0]
    a, b = set(off.multiples_id[w].tolist()), set(on.multiples_id[w].tolist())
    check(f'J0409+4640, 06h 2024-12-23, third 10-minute window: {len(w)} detections in {len(set(det["band"][w].tolist()))} bands, '
          f'{len(a)} approved groups, one group after the step', len(w) == 11 and len(a) == 2 and len(b) == 1, (len(w), a, b))
    check('06h: no approved group is broken, no image is held at two places', whole(off.multiples, on.multiples)
          and two_places(det, on.multiples) == 0)


def main():
    d = tempfile.mkdtemp(prefix='exopipe3_same_window_')
    KEY.SAME_WINDOW_LAST_BEAMS = None                          # the step after this one has its own test (test_catalog_last_step.py)
    try:
        test_key()
        test_image_rule()
        with Key(()):                                          # "off" below, whatever config says
            for tier in ('10min', 'deep'):
                det = sky(tier)
                off, on = test_all_nights(tier, det, d)
                test_probability(tier, det, on)
                test_rejoin(tier, det, off)
                test_append(tier, det, d, off, on)
                test_stage(tier, det, d)
            test_damaged_state(tier, d, on)
            test_j0409()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
