#!/usr/bin/env python3
"""The known sources as a content test of the grouping (lib/catalog/known_source_windows.py, run by grouping_stage.run_group; config
catalog_grouping.KNOWN_SOURCES; Gregg 2026-12-26: "Can't you use the known sources to get this right?").

On a synthetic sky (no data needed; both tiers, both Stokes) with detections of listed sources at their catalog positions:
  - a grouping of all nights, a night's append and a regroup pass, and the record counts the windows a plain loop counts;
  - POSITIVE CONTROL: the same sky without the same-window step of the multiples level (config SAME_WINDOW_AFTER empty) refuses;
  - a window whose bands are in two groups refuses every kind of run in both Stokes, names source, LST, date, window, bands and
    groups, saves no state and leaves the present products; an append is not refused for an earlier night's window;
  - a detection that a bright neighbor explains better does not count; two groups that one image shows at two places do not refuse;
  - a grouping of all 24 LST hours without one tested window refuses, one of fewer hours says so in its record; a list that cannot be
    used refuses; every position of the list, and of the neighbors, is the one written down here.
Where the site's data are mounted: the list's positions are also those of the files it names, and J0409+4640 of 2024-12-23 (06h, third
10-minute window; same_window_detections_06h_20261225.npz) refuses without the step and passes with it.

Run: python3 tests/test_known_source_windows.py
"""
import collections
import csv
import glob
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
import test_catalog_same_window as SW                                     # noqa: E402  (BEAM, NIGHTS, take, the 06h detections)

KEY = CFG.catalog_grouping
POS = {s[0]: (s[1], s[2]) for s in KEY.KNOWN_SOURCES}
LISTED = {'I': ('J0409+4640', 'J0953+0755', 'J1810+1744'), 'V': ('J0832+2919', 'J2332+1952')}
FOUR = (('10min', 'I'), ('10min', 'V'), ('deep', 'I'), ('deep', 'V'))
REFR = 110.0                                                              # arcsec, the shift at 36 MHz (one standard deviation)
SEED = 4                                                                  # one window of Stokes I is in two groups without the step, none with it
LOW, HIGH = ('27MHz', '32MHz', '36MHz'), ('41MHz', '46MHz', '50MHz')
# the list as it was measured: (right ascension, declination) in deg J2000 of every source and of every bright neighbor
SOURCES = {'J0409+4640': (62.49690528, 46.67334974), 'J2303+6523': (345.862083, 65.383111), 'J0034-0534': (8.590976, -5.576867),
           'J0205+6449': (31.408010, 64.828148), 'J0218+4232': (34.526494, 42.538160), 'J0814+7429': (123.747917, 74.484917),
           'J0953+0755': (148.288790, 7.926597), 'J1810+1744': (272.655353, 17.743717), 'J1816+4510': (274.149726, 45.176073),
           'J1921+2153': (290.436729, 21.883958), 'J1939+2134': (294.910666, 21.583090), 'J1959+2048': (299.903208, 20.804201),
           'J2215+5135': (333.886202, 51.593428), 'J1904-0707': (286.20023, -7.1293), 'J0832+2919': (128.06998, 29.32065),
           'J2332+1952': (352.96319, 19.93574)}
NEIGHBORS = {'J0218+4232': ((34.7854, 42.5435),), 'J0953+0755': ((148.7702, 7.9521),), 'J1816+4510': ((274.0167, 44.7100),),
             'J1939+2134': ((295.2297, 21.7041),), 'J2303+6523': ((346.3500, 65.6449), (346.1639, 65.6231), (345.8393, 65.5813))}
FAILS, N = [], [0]


def check(name, ok, detail=''):
    N[0] += 1
    print(('PASS  ' if ok else 'FAIL  ') + name + ('' if ok else f'  ({str(detail)[:700]})'), flush=True)
    if not ok:
        FAILS.append(name)
    return ok


class Set:
    """config values for the duration of a with-block"""

    def __init__(self, **kw):
        self.kw = kw

    def __enter__(self):
        self.old = {k: getattr(KEY, k) for k in self.kw}
        for k, v in self.kw.items():
            setattr(KEY, k, v)

    def __exit__(self, *a):
        for k, v in self.old.items():
            setattr(KEY, k, v)


def det_of(rows, tier, S):
    """grouping input of rows (LST, night, 10-minute window, band, ra, dec, S/N)"""
    c = list(zip(*rows)); n = len(rows); ra, de, snr = (np.array(c[k], float) for k in (4, 5, 6))
    key = [f'{L}|{d}T{t:02d}' if tier == '10min' else f'{L}|{d}' for L, d, t in zip(*c[:3])]
    d = dict(tier=tier, stokes=S, lst=np.array(c[0]), night=np.array(c[1]), key=np.array(key), band=np.array(c[3]), ra=ra % 360, dec=de,
             snr=snr, stat=np.array([0.42 * SW.BEAM[b] * 3600 for b in c[3]]) / np.abs(snr), sys=np.full(n, 40.0), fsig=np.full(n, 10.0),
             frame_shift=np.zeros(n), beam=np.array([SW.BEAM[b] for b in c[3]]) * 60.0, frame_generation='synthetic',
             cand_id=np.array([f'{k.replace("|", "_")}_{b}_{j:05d}' for j, (k, b) in enumerate(zip(key, c[3]))]))
    d['ra_raw'], d['dec_raw'] = d['ra'].copy(), d['dec'].copy(); d['sig'] = G.detection_sigma(d['stat'], d['sys'], tier)
    d['el'], d['q'] = G.elevation_pa(d, tier); d['C'] = G.covariance(d, tier)
    return d


def place(name, east=0.0, north=0.0):
    """the listed position plus an offset in arcsec, and the LST hour in which it is near the meridian"""
    ra, de = POS[name]
    return f'{int(ra // 15) % 24:02d}h', ra + east / 3600 / np.cos(np.radians(de)), de + north / 3600


def sky(tier, S, seed=None):
    """the listed sources of Stokes S in two 10-minute windows (deep: one hour) of every night, with a shift per window that grows as 1/frequency^2 (so that
    the bands of one window can come apart in the identity step), and unrelated detections"""
    r = np.random.default_rng(SEED if seed is None else seed); rows = []
    for name in LISTED[S]:
        for n in SW.NIGHTS:
            for t in r.choice(6, 2 if tier == '10min' else 1, replace=False).tolist():
                refr = r.normal(0, REFR)
                for b in r.choice(SW.BANDS, int(r.integers(4, 9)), replace=False).tolist():
                    k = refr * (36. / ({'Red': 32., 'Green': 50., 'Blue': 72.}.get(b) or float(b[:-3]))) ** 2; snr = r.uniform(7, 14)
                    e = 0.42 * SW.BEAM[b] * 3600 / snr
                    L, a, d = place(name, k + r.normal(0, e), 0.5 * k + r.normal(0, e)); rows.append((L, n, t, b, a, d, snr))
    for _ in range(200):
        L, a, _d = place(LISTED[S][int(r.integers(len(LISTED[S])))])
        rows.append((L, SW.NIGHTS[int(r.integers(8))], int(r.integers(6)), SW.BANDS[int(r.integers(11))], a + r.uniform(-12, 12),
                     r.uniform(5, 75), r.uniform(5, 7)))
    return rows


def split_window(name, n, t=0):
    """one window of a listed source whose low and high bands lie on two sides of its position, each 2.7 errors from it"""
    L, a, d = place(name); bands = LOW + HIGH
    err = np.sqrt(det_of([(L, n, t, b, a, d, 9.0) for b in bands], '10min', 'I')['C'][:, 0, 0])
    return [(L, n, t, b, *place(name, (2.7 if b in LOW else -2.7) * e)[1:], 9.0) for b, e in zip(bands, err)]


def plain_count(det):
    """{(source, window): detections} within 3 errors by a plain loop (the angle on the sphere, the error along it; no neighbor)"""
    out = collections.Counter()
    for i in range(len(det['ra'])):
        for name, (ra, de) in POS.items():
            a0, d0, a, d = np.radians([ra, de, det['ra'][i], det['dec'][i]])
            c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
            if c < 0.99:
                continue
            s = np.tan(np.arccos(min(c, 1.0))) * 206264.806; pa = np.arctan2(np.cos(d) * np.sin(a - a0), np.cos(d0) * np.sin(d)
                                                                             - np.sin(d0) * np.cos(d) * np.cos(a - a0))
            v = np.array([np.sin(pa), np.cos(pa)]) * s
            out[name, str(det['key'][i])] += bool(v @ np.linalg.inv(det['C'][i]) @ v <= 9.0)
    return {k: v for k, v in out.items() if v >= 2}


class Stage:
    """run_group in a directory of its own, with the content tests of the products"""

    def __init__(self, d, tier, S):
        self.d, self.tier, self.S, self.k = tempfile.mkdtemp(dir=d), tier, S, 0

    def run(self, det, mode=None, new=False):
        """(refusal or '', the run's summary)"""
        self.k += 1
        GS._utc = lambda: f'20261226T{self.k:06d}Z'      # the directories moved aside carry the second: here the run
        try:
            _p, summ, _r = GS.run_group(det, self.tier, self.S, self.d, f'{self.d}/state', f'run{self.k}', dict(master_catalog=None),
                                        group_mode=mode, new_state=new, check=lambda pp: TG.failures(pp, self.tier, self.S, None))
            return '', summ
        except GS.StageRefusal as e:
            return str(e), None

    def files(self):
        return {p: open(p, 'rb').read() for p in sorted(glob.glob(f'{self.d}/state/*.json') + glob.glob(f'{self.d}/grouping_{self.S}/*'))
                if os.path.isfile(p)}

    def refused(self):
        p = sorted(glob.glob(f'{self.d}/grouping_{self.S}.refused_*/summary.json'))
        return json.load(open(p[-1]))['known_sources'] if p else None


def test_list():
    check('config: 16 sources, named once, each with where its position is from', len(KEY.KNOWN_SOURCES) == len(POS) == 16
          and all(len(s) == 4 and s[3] for s in KEY.KNOWN_SOURCES))
    check('config: the three keys are ruled ones', all(CFG.ruled(f'catalog_grouping.{k}') for k in (
        'KNOWN_SOURCES', 'KNOWN_SOURCE_NEIGHBORS', 'KNOWN_SOURCE_ERRORS')))
    check('config: the position of every source, and of every neighbor, is the one it was measured with', POS == SOURCES
          and dict(KEY.KNOWN_SOURCE_NEIGHBORS) == NEIGHBORS, (POS, KEY.KNOWN_SOURCE_NEIGHBORS))
    far = [G._sep_arcsec(*POS[n], *p) / 60 for n, v in KEY.KNOWN_SOURCE_NEIGHBORS.items() for p in v]
    check('config: every neighbor lies 10 to 30 arcmin from its source', far and all(10 <= x <= 30 for x in far), far)
    check('config: the test uses the limit it was measured with, 3 errors', KEY.KNOWN_SOURCE_ERRORS == 3.0)
    two = KEY.KNOWN_SOURCES[:2]
    for what, kw in (('an empty list', dict(KNOWN_SOURCES=(), KNOWN_SOURCE_NEIGHBORS={})),
                     ('a name twice', dict(KNOWN_SOURCES=two + two[:1], KNOWN_SOURCE_NEIGHBORS={})),
                     ('a neighbor of a source that is not listed', dict(KNOWN_SOURCES=two[:1])),
                     ('a position off the sky', dict(KNOWN_SOURCES=(('J1', 12.0, 95.0, 'x'),), KNOWN_SOURCE_NEIGHBORS={})),
                     ('a neighbor off the sky', dict(KNOWN_SOURCES=two[:1], KNOWN_SOURCE_NEIGHBORS={two[0][0]: ((400.0, 1.0),)})),
                     ('a position that is no number', dict(KNOWN_SOURCES=(('J1', float('nan'), 5.0, 'x'),), KNOWN_SOURCE_NEIGHBORS={})),
                     ('no limit', dict(KNOWN_SOURCE_ERRORS=0.0))):
        with Set(**kw):
            r = SW.refusal(KW.listed)
        check(f'config: {what} REFUSES', 'KNOWN_SOURCES cannot be used' in r, r)
    files = {'ATNF': '/lustre/gh/main/clv15/pulsars_atnf.csv', 'clv15/LPTs.csv': '/lustre/gh/main/clv15/LPTs.csv'}
    if not all(os.path.exists(p) for p in files.values()):
        print('SKIP  the positions of the files the list names: not mounted here', flush=True)
        return
    for whence, p in files.items():
        with open(p, newline='') as f:
            have = {r['common_name'].replace('PSR ', ''): (float(r['ra_current']), float(r['dec_current'])) for r in csv.DictReader(f)}
        mine = [s for s in KEY.KNOWN_SOURCES if s[3] == whence]
        check(f'config: the {len(mine)} positions from {whence} are those of the file', mine and all(
            G._sep_arcsec(*have[s[0]], s[1], s[2]) < 0.1 for s in mine), mine)


def test_measure():
    """the parts of the test on a few detections with given groups"""
    n = SW.NIGHTS[0]; four = [(b, *place('J0409+4640', 30.0 * k, 0.0)) for k, b in enumerate(LOW + HIGH[:1])]
    det = det_of([(L, n, 2, b, a, d, 9.0) for b, L, a, d in four], '10min', 'I')

    def m(det, ids, tier='10min', S='I', mode='batch', **kw):
        rec = KW.measure(det, ids, tier, S, mode, **kw)
        return rec, KW.failures(rec)
    rec, bad = m(det, ['A'] * 4)
    check('one window in one group: tested, passes', (rec['windows'], rec['by_source'], rec['split'], bad) == (1, {'J0409+4640': 1}, [], []), rec)
    rec, bad = m(det, ['A', 'A', 'B', 'A'])
    check('the refusal names the source, the LST, the date, the window, and each group with its bands', len(bad) == 1 and all(
        x in bad[0] for x in ('J0409+4640', 'LST 04h', n, 'window T02', 'A (27MHz 32MHz 41MHz)', 'B (36MHz)')), bad)
    rec, bad = m(det_of([(L, n, 2, b, a, d, 9.0) for b, L, a, d in four], 'deep', 'V'), ['A', 'A', 'B', 'A'], 'deep', 'V')
    check('deep Stokes V: tested on its identities, and says so; its window is the hour', rec['level'] == 'identity' and len(bad) == 1
          and 'the hour' in bad[0], (rec, bad))
    check('the other three have the multiples level', all(m(det, ['A'] * 4, t, S)[0]['level'] == 'multiples' for t, S in FOUR[:3]))
    err = float(np.sqrt(det['C'][3][0, 0]))
    for u, k in ((2.9, 1), (3.1, 0)):
        x = det_of([(four[0][1], n, 2, '27MHz', *four[0][2:], 9.0), (four[0][1], n, 2, HIGH[0], *place('J0409+4640', u * err)[1:], 9.0)], '10min', 'I')
        check(f'a detection {u} errors from the position {"counts" if k else "does not count"}', m(x, ['A', 'B'])[0]['windows'] == k)
    ra, de = POS['J0409+4640']
    x = det_of([('04h', n, 2, b, (ra + 180) % 360, -de, 9.0) for b in LOW], '10min', 'I')
    check('detections at the opposite point of the sky do not count', m(x, ['A', 'B', 'C'])[0]['windows'] == 0)
    # one image at two places: two groups the grouping may not join
    for q, one in ((0.45, True), (0.55, False)):
        L, a, d = place('J0409+4640'); half = q * SW.BEAM['27MHz'] * 3600
        x = det_of([(L, n, 2, '27MHz', a, d, 9.0), (L, n, 2, '32MHz', a, d, 9.0),
                    (L, n, 2, '27MHz', *place('J0409+4640', half)[1:], 5.0)], '10min', 'I')
        x['C'] = x['C'] * 16; rec, bad = m(x, ['A', 'A', 'B'])
        check(f'two groups with two detections of one image {q} beam apart: ' + ('REFUSES' if one else 'counted, not refused'),
              (len(bad), rec['kept_apart'], len(rec['split'])) == ((1, 0, 1) if one else (0, 1, 1)), (rec, bad))
    x3 = SW.take(x, [0, 1, 2, 1]); x3['band'] = np.array(['27MHz', '32MHz', '27MHz', '36MHz'])
    check('three groups, two of which may be one source: REFUSES', len(m(x3, ['A', 'A', 'B', 'C'])[1]) == 1)
    L, a, d = place('J0409+4640'); two = [(L, n, 2, '27MHz', a, d, 9.0), (L, n, 2, '32MHz', a, d, 9.0)]
    away = [(L, n, 3, '27MHz', a, d, 9.0), (L, n, 3, '27MHz', a + 2.0, d, 9.0)]
    for rows, one in ((two, True), (two + away, False)):
        rec, bad = m(det_of(rows, '10min', 'I'), ['A', 'B'] * (len(rows) // 2))
        check('two groups that one image of ANOTHER window shows at two places: counted, not refused' if not one else
              'the same two groups without that window: REFUSES', (len(bad), rec['kept_apart']) == ((1, 0) if one else (0, 1)), (rec, bad))
    # a bright neighbor: a detection between the two belongs to the nearer one
    (a1, d1), = KEY.KNOWN_SOURCE_NEIGHBORS['J0218+4232']; a0, d0 = POS['J0218+4232']
    for f, k in ((0.4, 1), (0.6, 0)):
        x = det_of([('02h', n, 2, '41MHz', a0, d0, 9.0), ('02h', n, 2, '27MHz', a0 + f * (a1 - a0), d0 + f * (d1 - d0), 5.0)], '10min', 'I')
        x['C'][1] *= 9; rec, bad = m(x, ['A', 'B'])
        check(f'a detection {f:.0%} of the way to a bright neighbor: ' + ('counts' if k else 'does not count'), (rec['windows'], len(bad)) == (k, k), rec)
        with Set(KNOWN_SOURCE_NEIGHBORS={}):
            check('   without the neighbor in the list it counts', m(x, ['A', 'B'])[0]['windows'] == 1)
    # an append: only the windows it adds refuse
    key = {str(det['key'][0])}
    for what, earlier, refuses in (('an earlier night\'s window', key, 0), ('a window the append adds', set(), 1)):
        rec, bad = m(det, ['A', 'A', 'B', 'A'], mode='incremental', earlier=earlier)
        check(f'append: {what} in two groups: ' + ('REFUSES' if refuses else 'recorded and named, not refused'), len(bad) == refuses and len(rec['split']) == 1
              and rec['windows_added'] == refuses and (refuses or 'J0409+4640 04h' in KW.words(rec)), (bad, KW.words(rec)))
        check('   a regroup REFUSES it', len(m(det, ['A', 'A', 'B', 'A'], mode='regroup', earlier=earlier)[1]) == 1)
    # no window to test: the detections of no listed source, in all LST hours or in 23 of them on 210 nights
    empty = lambda hours, nights: det_of([(f'{h:02d}h', f'2025-{1 + k // 28:02d}-{1 + k % 28:02d}', 2, '41MHz', 15.0 * h + 7, 80.0, 9.0)   # noqa: E731
                                          for h in range(hours) for k in range(nights)], '10min', 'I')
    for hours, nights, mode, refuses in ((24, 1, 'batch', 1), (24, 2, 'regroup', 1), (24, 1, 'audit', 1), (23, 210, 'batch', 0),
                                         (1, 210, 'regroup', 0), (24, 1, 'incremental', 0)):
        x = empty(hours, nights); rec, bad = m(x, ['A'] * len(x['ra']), mode=mode)
        check(f'no tested window, {hours} LST hours on {nights} nights, mode {mode}: ' + ('REFUSES' if refuses else 'passes, and the record says so'),
              len(bad) == refuses and (rec['lst_hours'], rec['lst_nights']) == (hours, hours * nights) and (not refuses or 'tested nothing' in bad[0])
              and f'NOTHING WAS TESTED ({hours} of 24 LST hours' in KW.words(rec), (rec, bad))
    check('... with a tested window the record does not say so', 'NOTHING' not in KW.words(m(det, ['A'] * 4)[0]))


def test_stage(tier, S, d):
    rows = sky(tier, S); det = det_of(rows, tier, S); late = det['night'] == SW.NIGHTS[-1]; early = SW.take(det, np.nonzero(~late)[0]); tag = f'{tier} {S}'
    st = Stage(d, tier, S); r1, s1 = st.run(early, new=True); r2, s2 = st.run(det, 'incremental'); r3, s3 = st.run(det, 'regroup')
    check(f'{tag}: all nights, a night\'s append and a regroup pass', (r1, r2, r3) == ('', '', ''), (r1, r2, r3))
    if r1 or r2 or r3:
        return
    want = plain_count(det); k = s2['known_sources']; new = {str(x) for x in det['key'][late]}
    check(f'{tag}: the record counts the {len(want)} windows of a plain loop, {sum(w in new for _n, w in want)} of them the append\'s, per source',
          want and k['windows'] == s3['known_sources']['windows'] == len(want) and k['windows_added'] == sum(w in new for _n, w in want)
          and k['by_source'] == collections.Counter(n for n, _w in want) and s2['counts']['known_source_windows'] == len(want)
          and s1['known_sources']['windows_added'] == s1['known_sources']['windows'] == len(plain_count(early)), k)
    check(f'{tag}: summary.json holds the record', json.load(open(f'{st.d}/grouping_{S}/summary.json'))['known_sources'] == json.loads(json.dumps(
        s3['known_sources'])))
    if S == 'I':
        with Set(SAME_WINDOW_AFTER=()):
            off = Stage(d, tier, S); r, _ = off.run(det, new=True); k = off.refused()
        check(f'{tag}: POSITIVE CONTROL - without the same-window step the grouping REFUSES ({len(k["split"]) if k else 0} of '
              f'{k["windows"] if k else 0} windows split)', 'known source J' in r and k and k['split'] and not glob.glob(f'{off.d}/state/*.json'), r)
    away = [x[:4] + (x[4] + 1.0,) + x[5:] for x in rows]; r, s = Stage(d, tier, S).run(det_of(away, tier, S), new=True)
    check(f'{tag}: a grouping of a few LST hours without a listed source passes', r == '' and s['known_sources']['windows'] == 0, r)
    away += [(f'{h:02d}h', SW.NIGHTS[0], 0, '41MHz', 15.0 * h + 7, 80.0, 6.0) for h in range(24)]
    r, _ = Stage(d, tier, S).run(det_of(away, tier, S), new=True)
    check(f'{tag}: a grouping of all LST hours in which no listed source has a window REFUSES', 'tested nothing' in r, r)


def test_split(tier, S, d):
    """a window of the last night in two groups; then as an earlier night's. Stokes I: without the same-window step, which joins
    this window too, on a sky with no other split window"""
    tag = f'{tier} {S}'; rows = sky(tier, S, 1)
    name = LISTED[S][0]; two = split_window(name, SW.NIGHTS[-1], 0 if tier == '10min' else 9)
    rest = [x for x in rows if not (x[:2] == two[0][:2] and (tier == 'deep' or x[2] == 0))]
    det2 = det_of(rest + two, tier, S); early2 = SW.take(det2, np.nonzero(det2['night'] != SW.NIGHTS[-1])[0])
    st = Stage(d, tier, S); st.run(early2, new=True); had = st.files(); r, _ = st.run(det2, 'incremental'); k = st.refused()
    check(f'{tag}: an append whose window of {name} is in two groups REFUSES and names it', all(x in r for x in (
        name, f'LST {two[0][0]}', SW.NIGHTS[-1], 'window T00' if tier == '10min' else 'the hour', *LOW, *HIGH)), r)
    check(f'{tag}: ... the state and the present products stay as they were; the refused products keep the record',
          had and st.files() == had and k and [x['source'] for x in k['split'] if x['refuses']] == [name], k)
    r, _ = Stage(d, tier, S).run(det2, new=True)
    check(f'{tag}: ... a grouping of all nights REFUSES it too', name in r and SW.NIGHTS[-1] in r, r)
    more = det_of(rest + two + [(L, '2025-03-20', t, b, a, dd, s) for L, n, t, b, a, dd, s in rows if n == SW.NIGHTS[0]], tier, S)
    held = KW.failures
    try:
        KW.failures = lambda rec: []                     # a state from before the test
        st = Stage(d, tier, S); st.run(det2, new=True)
    finally:
        KW.failures = held
    r, s = st.run(more, 'incremental'); r3, _ = st.run(more, 'regroup')
    check(f'{tag}: ... in a state that holds it a later night is appended, the window is in the record; a regroup REFUSES', r == '' and name in r3
          and [(x['source'], x['date'], x['added']) for x in s['known_sources']['split']] == [(name, SW.NIGHTS[-1], False)], (r, r3))


def test_j0409():
    if not os.path.exists(SW.REAL):
        print(f'SKIP  J0409+4640 of 2024-12-23: {SW.REAL} is not mounted here', flush=True)
        return
    with np.load(SW.REAL) as z:
        det = {k: (z[k] if z[k].ndim else str(z[k])) for k in z.files}
    out = {}
    for step in ((), SW.BOTH):
        with Set(SAME_WINDOW_AFTER=step):
            rec = KW.measure(det, G.group_catalog(det, '10min', 'I', run_label='06h').multiples_id, '10min', 'I', 'batch')
            out[bool(step)] = (rec['windows'], KW.failures(rec))
    bad = out[False][1]
    check(f'J0409+4640, 06h 2024-12-23, window T02: REFUSES without the step, passes with it ({out[True][0]} windows tested)',
          len(bad) == 1 and all(x in bad[0] for x in ('J0409+4640', 'LST 06h', '2024-12-23', 'window T02')) and out[True][1] == [] and out[True][0] > 0, out)


def main():
    d = tempfile.mkdtemp(prefix='exopipe3_known_sources_')
    try:
        test_list()
        test_measure()
        for tier, S in FOUR:
            test_stage(tier, S, d)
            with Set(SAME_WINDOW_AFTER=()):                     # Stokes V does not run the step
                test_split(tier, S, d)
        test_j0409()
    finally:
        shutil.rmtree(d, ignore_errors=True)
    print(f'{N[0] - len(FAILS)} of {N[0]} checks passed')
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
