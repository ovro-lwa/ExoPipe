#!/usr/bin/env python
"""photometry_table T4_remeasure: the frames it re-measures cover every Stokes with an admitted frame, at any frame count
(lib/photometry/tests.py _t4_sample, _t4; until 2026-12-22 one fixed step over all the frames of the shard file picked no
Stokes V frame at some counts, e.g. three dates in both Stokes, and a table without target rows passed).

A synthetic shard, 10h 46 MHz: up to 40 dates in Stokes I and V, one small noise frame per date and Stokes, the forced table and
the admission file written here the way the engine prints them. Asserts, for 1 to 40 admitted frames in Stokes I only, in
Stokes V only and mixed (every split for the choice of frames; one V frame, one I frame, half and half through the whole test):
  1. the choice: at least one frame of each Stokes present, 3 frames of one Stokes and 2 + 2 of two (fewer where there are
     fewer), never below the 3 of the old choice, no frame twice, the first and the last of each Stokes, the same for any order;
  2. a right table passes and the result names the frames of each Stokes; a wrong value, or a wrong stamp rms, in the only
     Stokes V frame (or the only Stokes I frame) fails, and so does a frame wrong in every row of one Stokes;
  3. nothing measured fails: an empty table with admitted frames, a Stokes without target rows, a missing frame file, frames
     node-local to another host (one Stokes or all), a table without its columns; target rows without an admitted frame fail;
     a shard whose every frame the admission file refuses passes as '0 rows', the frames and their reasons named, one whose
     admission file lists no frame fails; a staged copy that is gone is read at its original;
  4. mutants: the old choice (one step over all the frames) refuses right tables, and without the per-Stokes check lets a wrong
     Stokes V frame through at the counts listed; without that check an empty table passes.
Data-free: the sample lists and the exclusion list are replaced. Run: python tests/test_photometry_t4_sample.py
"""
import csv
import gzip
import inspect
import os
import random
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')

import numpy as np                                                   # noqa: E402
from astropy.io import fits                                          # noqa: E402
from astropy.wcs import WCS                                          # noqa: E402
from scipy.ndimage import map_coordinates                            # noqa: E402

from exopipe.phase3.config import CFG                                # noqa: E402
from exopipe.phase3.lib.photometry import tests as T                 # noqa: E402

FAILS = []
NMAX = 40                                                            # frames
LST, BAND = '10h', '46MHz'
DATES = ['2099-%02d-%02d' % (1 + i // 28, 1 + i % 28) for i in range(NMAX)]
RA0, DEC0, NPIX, CD = 154.25, 49.8, 96, 0.05                         # deg, deg, pixels, deg / pixel
TARGETS = [('HWJ', 'T0', RA0, DEC0), ('HWJ', 'T1', RA0 + 0.4315001, DEC0 + 0.3287), ('10pc', 'T2', RA0 - 0.422896123, DEC0 - 0.2)]
SCRATCH = tempfile.mkdtemp(prefix='t4_sample_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None)


class _NoExclusion:
    @staticmethod
    def is_excluded(lst, band, date):
        return False


T._excl = lambda scope=None: _NoExclusion
T._list_positions = lambda: {(t, n): [(ra, dec)] for t, n, ra, dec in TARGETS}


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + ('' if ok else '  %s' % (detail,)), flush=True)
    if not ok:
        FAILS.append(name)


def measure(d, w, ra, dec):
    """Value (bilinear) and stamp rms (1.4826 x MAD of the 41 x 41 stamp without its 5 x 5 core), written out here."""
    x, y = (float(v) for v in w.world_to_pixel_values(ra, dec))
    xi, yi = int(round(x)), int(round(y))
    s = d[yi - 20:yi + 21, xi - 20:xi + 21].copy()
    s[18:23, 18:23] = np.nan
    s = s[np.isfinite(s)]
    return float(map_coordinates(d, [[y], [x]], order=1)[0]), 1.4826 * float(np.median(np.abs(s - np.median(s))))


def make_frames():
    """{(date, Stokes): (path, [(value, rms) of each target])}: one noise frame per date and Stokes."""
    h = fits.Header()
    for k, v in (('CTYPE1', 'RA---SIN'), ('CTYPE2', 'DEC--SIN'), ('CRVAL1', RA0), ('CRVAL2', DEC0), ('CRPIX1', NPIX / 2 + 0.5),
                 ('CRPIX2', NPIX / 2 + 0.5), ('CDELT1', -CD), ('CDELT2', CD), ('CUNIT1', 'deg'), ('CUNIT2', 'deg')):
        h[k] = v
    rng, out = np.random.RandomState(20261222), {}
    os.makedirs(os.path.join(SCRATCH, 'frames'))
    for d in DATES:
        for S in 'IV':
            p = os.path.join(SCRATCH, 'frames', '%s_%s.fits' % (d, S))
            fits.writeto(p, (0.1 * rng.standard_normal((NPIX, NPIX))).astype(np.float32), h)
            with fits.open(p, memmap=False) as f:
                a, w = f[0].data.astype(np.float64), WCS(f[0].header).celestial
            out[(d, S)] = (p, [measure(a, w, ra, dec) for _, _, ra, dec in TARGETS])
    return out


FRAMES = make_frames()
RUN = os.path.join(SCRATCH, 'run')
os.makedirs(os.path.join(RUN, 'out'))
COLUMNS = list(T.FORCED_COLUMNS) + list(T.RADIO_COLUMNS) + list(T.ENTRY_COLUMNS)


def shard(frames, rows=None, wrong=(), rms_wrong=(), paths=None, drop=(), refused=()):
    """out/forced_000.csv.gz and out/frames_000.csv of the admitted ``frames`` [(date, Stokes)]: target rows of ``rows`` (default
    all of them), the value of the ``wrong`` frames times 1.5 and the rms of the ``rms_wrong`` ones (snr and flux_pbcorr
    follow, so only a re-measurement can tell), other ``paths`` {frame: path}, columns ``drop``, admission rows ``refused``."""
    out = []
    for d, S in (frames if rows is None else rows):
        for (tag, nm, ra, dec), (v, r) in zip(TARGETS, FRAMES[(d, S)][1]):
            v = float('%.5g' % (v * (1.5 if (d, S) in wrong else 1)))
            r = float('%.5g' % (r * (1.5 if (d, S) in rms_wrong else 1)))
            x = dict.fromkeys(COLUMNS, '')
            x.update(sample=tag, target=nm, lst=LST, band=BAND, date=d, stokes=S, kind='target', ra='%.5f' % ra,
                     dec='%.5f' % dec, elev='45.00', value='%.5g' % v, rms='%.5g' % r, snr='%.3f' % (v / r), pb='0.5000',
                     flux_pbcorr='%.5g' % (v / 0.5), target_ra='%.5f' % ra, target_dec='%.5f' % dec, pos_kind='none',
                     pos_reason='x')
            out.append({k: y for k, y in x.items() if k not in drop})
    p = os.path.join(RUN, 'out', 'forced_000.csv.gz')
    with gzip.open(p, 'wt', newline='', compresslevel=1) as f:
        w = csv.DictWriter(f, fieldnames=[k for k in COLUMNS if k not in drop])
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(RUN, 'out', 'frames_000.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['lst', 'band', 'date', 'stokes', 'path', 'admitted', 'reason', 'n_targets', 'n_controls'])
        for d, S in frames:
            w.writerow([LST, BAND, d, S, (paths or {}).get((d, S), FRAMES[(d, S)][0]), '1', '', len(TARGETS), 0])
        for d, S in refused:
            w.writerow([LST, BAND, d, S, FRAMES[(d, S)][0], '0', 'excluded epoch (data_decisions)', 0, 0])
    T._CACHE.clear()
    return p


def t4(p, fn=None):
    """(passed, measured, detail) of T4 (or a mutant ``fn`` of _t4) on the table."""
    T._CACHE.clear()
    return (fn or T._t4)(p, T._table(p))


def mixes(n):
    """{name: the n admitted frames}: one Stokes, one frame of the other one, half and half."""
    m = {'I only': [(d, 'I') for d in DATES[:n]], 'V only': [(d, 'V') for d in DATES[:n]]}
    if n > 1:
        for name, nv in (('one V', 1), ('one I', n - 1), ('half', n // 2)):
            # the single frame of a Stokes in the middle of the dates, not at an end
            i, v = DATES[:n - nv], DATES[:nv]
            if nv == 1:
                v = [DATES[(n - 1) // 2]]
            if n - nv == 1:
                i = [DATES[(n - 1) // 2]]
            m[name] = [(d, 'I') for d in i] + [(d, 'V') for d in v]
    return m


def mutant(changes, name='_t4'):
    """_t4 with source changes, and the names they define, in a copy of the module's names."""
    src = inspect.getsource(T._t4_sample) + '\n\n' + inspect.getsource(T._t4)
    for a, b in changes:
        assert src.count(a) == 1, (src.count(a), a)
        src = src.replace(a, b)
    ns = dict(vars(T))
    exec(compile(src, 'mutant', 'exec'), ns)
    return ns[name]


def old_choice(keys, n):
    """The frames T4 re-measured until 2026-12-22."""
    ks = sorted(keys)
    return ks[::max(1, len(ks) // max(1, n))][:n]


def test_choice():
    n0, bad, missed = CFG.photometry_measure.T4_FRAMES, [], []
    rng = random.Random(1222)
    for n in range(1, NMAX + 1):
        for nv in range(n + 1):
            by = {'I': [(LST, BAND, d, 'I') for d in DATES[:n - nv]], 'V': [(LST, BAND, d, 'V') for d in DATES[:nv]]}
            by = {S: k for S, k in by.items() if k}
            keys = [k for v in by.values() for k in v]
            got = T._t4_sample(keys, n0)
            rng.shuffle(keys)
            quota = 3 if len(by) == 1 else 2
            ok = got == T._t4_sample(keys, n0) and len(set(got)) == len(got) and set(got) <= set(keys) \
                and all([k for k in got if k[3] == S][0] == v[0] and sum(k[3] == S for k in got) == min(quota, len(v))
                        and (min(quota, len(v)) == 1 or [k for k in got if k[3] == S][-1] == v[-1]) for S, v in by.items()) \
                and min(n, n0) <= len(got) <= n0 + 1
            if not ok:
                bad.append((n - nv, nv, got))
            if {k[3] for k in old_choice(keys, n0)} != set(by):
                missed.append((n - nv, nv))
    check('choice: 1 to %d frames, every split into Stokes I and V (%d shards)' % (NMAX, NMAX * (NMAX + 3) // 2), not bad, bad[:3])
    check('choice: the old one missed a Stokes at %d of them, e.g. 3 I + 3 V' % len(missed), (3, 3) in missed, missed[:10])
    check('choice: T4_FRAMES 0 or 1 still takes one of each Stokes', all(
        {k[3] for k in T._t4_sample([(LST, BAND, d, S) for d in DATES[:9] for S in 'IV'], n)} == {'I', 'V'} for n in (0, 1)))


def test_counts():
    """The whole test at 1 to 40 frames, and the mutants' failures at the same shards."""
    sample = '    for k in _t4_sample(rows, m.T4_FRAMES):\n'
    old = '    _k = sorted(rows)\n    for k in _k[::max(1, len(_k) // max(1, m.T4_FRAMES))][:m.T4_FRAMES]:\n'
    gate = '    for S in sorted({k[3] for k in fpath} - set(frames)):\n'
    m_old = mutant([(sample, old)])
    m_old_open = mutant([(sample, old), (gate, '    for S in ():\n')])
    right, caught, rms, allrows, old_refuses, old_passes = [], [], [], [], [], []
    n_right = n_wrong = 0
    for n in range(1, NMAX + 1):
        for name, fr in mixes(n).items():
            p = shard(fr)
            ok, k, detail = t4(p)
            want = {S: min(3 if len({s for _, s in fr}) == 1 else 2, sum(s == S for _, s in fr)) for S in {s for _, s in fr}}
            n_right += 1
            if not (ok and k == 3 * sum(want.values()) and all('%d Stokes %s' % (c, S) in detail for S, c in want.items())):
                right.append((n, name, ok, k, detail))
            if t4(p, m_old)[0] is not True:
                old_refuses.append((n, name))
            for S in want:                                       # the only frame of a Stokes wrong; every frame of a Stokes wrong
                mine = [f for f in fr if f[1] == S]
                for what, kw in (('value', 'wrong'), ('rms', 'rms_wrong')):
                    if len(mine) > 1 and kw == 'rms_wrong':
                        continue
                    p = shard(fr, **{kw: mine})
                    ok, _, detail = t4(p)
                    n_wrong += 1
                    hit = ok is False and '_%s)' % S in detail
                    if not hit:
                        (caught if len(mine) == 1 and kw == 'wrong' else rms if kw == 'rms_wrong' else allrows).append(
                            (n, name, S, ok, detail))
                    if kw == 'wrong' and t4(p, m_old_open)[0]:
                        old_passes.append((n, name, S))
    check('right table: passes at 1 to %d frames, I only, V only and mixed (%d shards), the frames of each Stokes named'
          % (NMAX, n_right), not right, right[:3])
    check('wrong value in the only frame of a Stokes: caught at every count', not caught, caught[:3])
    check('wrong stamp rms in the only frame of a Stokes: caught at every count', not rms, rms[:3])
    check('every frame of one Stokes wrong: caught at every count (%d wrong tables in all)' % n_wrong, not allrows, allrows[:3])
    check('mutant, the old choice: refuses the right table at %d shards' % len(old_refuses), len(old_refuses) > 0)
    v_missed = [x for x in old_passes if x[1:] == ('one V', 'V')]
    check('mutant, the old choice without the per-Stokes check: a wrong value in the only Stokes V frame passes at %d of %d counts'
          % (len(v_missed), NMAX - 1), len(v_missed) > 0, old_passes[:5])
    print('  old choice: right tables refused at %s; the wrong only V frame passes at n = %s' % (
        old_refuses[:12], [x[0] for x in v_missed]))


def test_nothing_measured():
    fr = [(d, S) for d in DATES[:3] for S in 'IV']
    only_i = [f for f in fr if f[1] == 'I']
    gate = '    for S in sorted({k[3] for k in fpath} - set(frames)):\n'
    no_gate = mutant([(gate, '    for S in ():\n')])

    def refused(case, p, *words):
        ok, _, detail = t4(p)
        check('refused: ' + case, ok is False and all(w in detail for w in words), (ok, detail))
    p = shard(fr, rows=[])
    refused('an empty table with 3 admitted frames of each Stokes', p, 'Stokes I', 'Stokes V', 'none of its 3 admitted frames',
            'no target row in the table')
    check('mutant, no per-Stokes check: the empty table passes', t4(p, no_gate)[0] is True)
    p = shard(fr, rows=only_i)
    refused('no target row in Stokes V', p, 'Stokes V: none of its 3 admitted frames', 'no target row in the table')
    check('mutant, no per-Stokes check: no target row in Stokes V passes', t4(p, no_gate)[0] is True)
    refused('a table without its value column', shard(fr, drop=('value',)), 'Stokes I', 'Stokes V')
    refused('target rows of a frame the admission file does not hold', shard(only_i, rows=fr), 'without an admitted frame')
    refused('target rows of a frame the admission file refused', shard(only_i, rows=only_i + [(DATES[0], 'V')],
                                                                       refused=[(DATES[0], 'V')]), 'without an admitted frame')
    refused('a missing frame file', shard(fr, paths={(DATES[0], 'V'): os.path.join(SCRATCH, 'gone.fits')}), 'missing frame')
    p = shard(fr)
    os.remove(os.path.join(RUN, 'out', 'frames_000.csv'))
    refused('no admission file', p, 'admission file frames_000.csv missing')
    p = shard([], rows=[], refused=fr)
    ok, k, detail = t4(p)
    check('every frame refused by the admission file as excluded, no target row: passes, 0 measured, "excluded, 0 rows" and the '
          'frames named', (ok, k) == (True, 0) and detail.startswith('excluded, 0 rows') and '%s %s' % (LST, BAND) in detail
          .replace('_', ' ') and all(d in detail for d, _ in fr), (ok, k, detail))
    refused('no target row and an admission file that lists no frame', shard([], rows=[]), 'nothing to test', 'lists no frame')

    # frames node-local to another host: a stand-in for node_local_elsewhere that knows the directory /elsewhere
    real = T.node_local_elsewhere
    T.node_local_elsewhere = lambda x: x.startswith('/elsewhere/')
    try:
        away = {f: '/elsewhere/%s_%s.fits' % f for f in fr}
        refused('every Stokes V frame node-local to another host', shard(fr, paths={f: q for f, q in away.items() if f[1] == 'V'}),
                'Stokes V: none of its 3 admitted frames', 'node-local to another host')
        refused('every frame node-local to another host', shard(fr, paths=away), 'Stokes I', 'Stokes V')
        ok, k, detail = t4(shard(fr, paths={(DATES[0], 'V'): away[(DATES[0], 'V')]}))
        check('one of the two sampled V frames elsewhere: passes on the other one, and says so', ok is True and k == 9
              and '1 frames not checkable here' in detail and '1 Stokes V' in detail, (ok, k, detail))
    finally:
        T.node_local_elsewhere = real

    # a staged run: the admission file names the copies; one that is gone is read at its original (stage_list.txt)
    stage = os.path.join(SCRATCH, 'stage')
    p = shard(fr, paths={f: stage + FRAMES[f][0] for f in fr})
    refused('staged copies gone, no stage list', p, 'missing frame')
    with open(os.path.join(RUN, CFG.photometry_frames.STAGE_LIST_FILE), 'w') as f:
        f.write(''.join('%s\n' % q for q in sorted(FRAMES[x][0] for x in fr)))
    try:
        ok, k, detail = t4(p)
        check('staged copies gone: read at their originals', ok is True and k == 12, (ok, k, detail))
    finally:
        os.remove(os.path.join(RUN, CFG.photometry_frames.STAGE_LIST_FILE))


def test_through_the_class():
    """The product class (core.validate.run), as the step runs it: T4 of the right table passes, of the wrong V frame fails. T7
    and T8 need the shard's frame list, which this synthetic shard has not (test_photometry_beam_map.py, test_photometry.py)."""
    from exopipe.phase3.core import validate
    fr = [(d, 'I') for d in DATES[:3]] + [(DATES[1], 'V')]
    for wrong, want in (((), True), (((DATES[1], 'V'),), False)):
        r = {x['name'].split('.')[-1]: x['passed'] for x in validate.run('photometry_table', shard(fr, wrong=wrong))}
        others = [k for k, v in r.items() if k.startswith('T') and k[:2] not in ('T4', 'T7', 'T8') and v is not True]
        check('class photometry_table, 3 I + 1 V%s: T4 %s, T1 T2 T3 T5 T6 pass' % (' (V wrong)' if wrong else '', want),
              [v for k, v in r.items() if k.startswith('T4')] == [want] and not others, r)


def main():
    try:
        for t in (test_choice, test_counts, test_nothing_measured, test_through_the_class):
            t()
    finally:
        shutil.rmtree(SCRATCH, ignore_errors=True)
    print('\n%s' % ('FAILED: %s' % FAILS if FAILS else 'all checks passed'))
    return 1 if FAILS else 0


if __name__ == '__main__':
    sys.exit(main())
