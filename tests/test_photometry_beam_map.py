#!/usr/bin/env python
"""photometry_table T7_beam_map: the printed pb of every deep forced target row is the beam map of the row's OWN Stokes
(lib/photometry/tests.py _t7; DEFECT-20261222-DEEP-FORCED-STOKES-V-CORRECTED-WITH-THE-STOKES-I-BEAM-MAP: until 2026-12-22 the
engine divided the Stokes V rows by the map of the cell's first listed frame, which is Stokes I, and no test noticed).

A synthetic cell, 10h 46 MHz: two dates x Stokes I and V, one beam map per Stokes that differ by 0.005 to 0.029 at the targets
(the real ones: at most 0.029 at the targets of 10h 2026-12-12), and forced tables written here the way the engine prints them.
Asserts:
  1. a table on the right maps passes T7 (every target row, both maps) and T6;
  2. it fails T7, and still passes T6 (the hole), when the map is the first frame's (exactly the Stokes V rows), when the Stokes
     are swapped (every row), and it fails when one row's pb is one unit off in the 4th decimal or printed with 1 decimal;
  3. the frame list decides: V rows that name the Stokes I map fail even when the table agrees with that map; a row the list
     does not hold, a missing list, a missing map fail; without ctx the list beside out/ is read, frames_07.csv then frames_09.csv;
  4. a map node-local to another host is counted, not failed, and the other map is still compared; a target outside the map
     prints 'nan'; an entry no longer in the sample lists is looked up at its printed position;
  5. mutants of _t7 (the map of the cell's first frame, the Stokes swapped, the tolerance widened to 0.05, a sample of the
     first frame only) each let at least one wrong table through or refuse the right one: the assertions above notice each.
Data-free: the sample lists and the exclusion list are replaced. Run: python tests/test_photometry_beam_map.py
"""
import csv
import gzip
import inspect
import os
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
LST, BAND, DATES = '10h', '46MHz', ('2099-01-01', '2099-01-02')
RA0, DEC0, NPIX, CD = 154.25, 49.8, 200, 0.05                        # deg, deg, pixels, deg / pixel
TARGETS = [('HWJ', 'T%d' % i, RA0 + a, DEC0 + b) for i, (a, b) in enumerate(
    ((0.0, 0.0), (1.4315001, 0.3287), (-1.422896123, -0.34941617), (2.5, -2.25), (-3.1, 2.75)))]
OUTSIDE = ('10pc', 'off the map', RA0 + 7.2, DEC0)                   # < 25 px from the map edge: pb nan, flux_pbcorr blank
FLUX = 0.12345                                                       # Jy/beam at every target
SCRATCH = tempfile.mkdtemp(prefix='beam_map_', dir=os.environ.get('EXOPIPE3_TEST_SCRATCH') or None)


def check(name, ok, detail=''):
    print(('PASS ' if ok else 'FAIL ') + name + ('' if ok else '  %s' % (detail,)), flush=True)
    if not ok:
        FAILS.append(name)


class _NoExclusion:
    @staticmethod
    def is_excluded(lst, band, date):
        return False


T._excl = lambda scope=None: _NoExclusion
T._list_positions = lambda: {(t, n): [(ra, dec)] for t, n, ra, dec in TARGETS + [OUTSIDE]}


def map_header():
    h = fits.Header()
    for k, v in (('CTYPE1', 'RA---SIN'), ('CTYPE2', 'DEC--SIN'), ('CRVAL1', RA0), ('CRVAL2', DEC0), ('CRPIX1', NPIX / 2 + 0.5),
                 ('CRPIX2', NPIX / 2 + 0.5), ('CDELT1', -CD), ('CDELT2', CD), ('CUNIT1', 'deg'), ('CUNIT2', 'deg')):
        h[k] = v
    return h


def gains():
    """{Stokes: map}: a tilted primary beam (0.35 to 0.95) and a Stokes V map 0.005 to 0.029 above it."""
    yy, xx = np.mgrid[0:NPIX, 0:NPIX] / float(NPIX)
    gi = 0.35 + 0.35 * xx + 0.25 * yy
    return {'I': gi, 'V': gi + 0.005 + 0.024 * yy}


def pb_at(path, ra, dec):
    with fits.open(path, memmap=False) as h:
        d, w = h[0].data.astype(float), WCS(h[0].header).celestial
    x, y = (float(v) for v in w.world_to_pixel_values(ra, dec))
    if not (25 < x < NPIX - 26 and 25 < y < NPIX - 26):
        return float('nan')
    return float(map_coordinates(d, [[y], [x]], order=1)[0])


def cell(name, listed=None):
    """(<run>/, frame rows) of a fresh run: the two maps, the frame list. ``listed`` {Stokes: Stokes whose map its rows name}."""
    run = os.path.join(SCRATCH, name)
    cf = os.path.join(run, 'coadd', '%s_%s' % (LST, BAND), 'coadd_final')
    os.makedirs(cf)
    os.makedirs(os.path.join(run, 'out'))
    maps = {}
    for S, g in gains().items():
        maps[S] = os.path.join(cf, CFG.photometry_frames.PB_NAME[S].format(band=BAND))
        fits.writeto(maps[S], g.astype(np.float32), map_header())
    rows = [dict(lst=LST, band=BAND, date=d, stokes=S, path='%s/%s_%s.fits' % (run, d, S), pb_path=maps[(listed or {}).get(S, S)],
                 parent_path='', weights_path='', thermnoi='') for S in 'IV' for d in DATES]
    write_list(os.path.join(run, 'frames_07.csv'), rows)
    return run, rows, maps


def write_list(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(CFG.photometry_frames.FRAME_LIST_COLUMNS))
        w.writeheader()
        w.writerows(rows)


def table(run, rows, pick, edit=None):
    """out/forced_000.csv.gz as the engine prints it, the beam map of frame row ``r`` = pick(r); ``edit`` changes printed rows."""
    H = list(T.FORCED_COLUMNS) + list(T.RADIO_COLUMNS) + list(T.ENTRY_COLUMNS)
    out = []
    for r in rows:
        for tag, nm, ra, dec in TARGETS + [OUTSIDE]:
            pb = pb_at(pick(r), ra, dec)
            x = dict.fromkeys(H, '')
            x.update(sample=tag, target=nm, lst=r['lst'], band=r['band'], date=r['date'], stokes=r['stokes'], kind='target',
                     ra='%.5f' % ra, dec='%.5f' % dec, elev='45.00', value='%.5g' % FLUX, rms='0.1', snr='%.3f' % (FLUX / 0.1),
                     pb='%.4f' % pb, flux_pbcorr='%.5g' % (FLUX / pb) if pb > 0.1 else '', target_ra='%.5f' % ra,
                     target_dec='%.5f' % dec)
            out.append(x)
    if edit:
        edit(out)
    p = os.path.join(run, 'out', 'forced_000.csv.gz')
    with gzip.open(p, 'wt', newline='') as f:
        w = csv.DictWriter(f, fieldnames=H)
        w.writeheader()
        w.writerows(out)
    T._CACHE.clear()
    return p


def own(rows):
    """The map each frame row names (the engine since 2026-12-22)."""
    return lambda r: r['pb_path']


def first_frame(rows):
    """The map of the cell's first listed frame for every row (the engine until 2026-12-22)."""
    return lambda r: rows[0]['pb_path']


def swapped(rows):
    other = {r['stokes']: r['pb_path'] for r in rows}
    return lambda r: other['V' if r['stokes'] == 'I' else 'I']


def set_pb(k, text):
    def fn(out):
        pb = text(out[k]['pb'])
        out[k].update(pb=pb, flux_pbcorr='%.5g' % (FLUX / float(pb)))
    return fn


N_PER_FRAME = len(TARGETS) + 1
IN_MAP = len(TARGETS)                                                # rows of a frame inside the map (the other prints nan)


def tables(t7):
    """{case: failure text} of the cases of one cell, judged by ``t7`` (path, ctx) -> (passed, value, detail). Empty = all as
    they must be. The same cases judge the shipped _t7 and each mutant."""
    wrong = {}

    def expect(case, pick, passed, value, edit=None):
        run, rows, _ = cell(tempfile.mktemp(prefix='c_', dir='').lstrip('/'))
        p = table(run, rows, pick(rows), edit)
        try:
            got = t7(p, dict(frames_csv=os.path.join(run, 'frames_07.csv')))
        except Exception as e:                                       # noqa: BLE001 - validate.run records it as a failure
            got = (False, None, '%s: %s' % (type(e).__name__, e))
        if (got[0], got[1]) != (passed, value):
            wrong[case] = 'expected %s %s, got %s' % (passed, value, got)
        t6 = T.t6(p)
        if not t6[0]:
            wrong[case + ' (T6)'] = t6[2]
        shutil.rmtree(run)
    n = N_PER_FRAME * len(DATES)
    expect('right maps', own, True, 2 * n)
    expect('map of the first frame', first_frame, False, IN_MAP * len(DATES))
    expect('Stokes swapped', swapped, False, 2 * IN_MAP * len(DATES))
    for k in (0, 2 * n - 2):                                         # an I row of the first frame, a V row of the last
        expect('row %d one unit off in the 4th decimal' % k, own, False, 1, set_pb(k, lambda s: '%.4f' % (float(s) + 1e-4)))
    expect('one row printed with 1 decimal', own, False, 1, set_pb(3, lambda s: '%.1f' % float(s)))
    return wrong


# ---- 0. the synthetic maps differ as the real ones do: by more than the printing, by less than a tolerance of 0.05
run, rows, maps = cell('maps')
dev = [abs(pb_at(maps['V'], ra, dec) - pb_at(maps['I'], ra, dec)) for _, _, ra, dec in TARGETS]
check('synthetic cell: the two maps differ by 0.005 to 0.03 at every target', 0.005 < min(dev) and max(dev) < 0.03, dev)

# ---- 1., 2. the shipped test on right and wrong tables
wrong = tables(lambda p, ctx: T.t7(p, **ctx))
check('T7: the right table passes on every target row; the first frame\'s map fails exactly the Stokes V rows, swapped Stokes '
      'fail every row, one row 0.0001 off or printed with 1 decimal fails; T6 passes all of them', not wrong, wrong)

# ---- 3. the frame list
run, rows, maps = cell('names_i_map', listed={'V': 'I'})
p = table(run, rows, own(rows))
r = T.t7(p, frames_csv=os.path.join(run, 'frames_07.csv'))
check('T7: V rows whose frame list names the Stokes I map fail although the table agrees with that map',
      not r[0] and r[1] == N_PER_FRAME * len(DATES) and 'names PB_deep_R075_46MHz.fits, Stokes V needs PB_deep_46MHz.fits' in r[2], r)
run, rows, maps = cell('lists')
p = table(run, rows, own(rows))
r = T.t7(p)
check('T7 without ctx reads the frame list beside out/', r[0] and r[1] == 4 * N_PER_FRAME, r)
os.rename(os.path.join(run, 'frames_07.csv'), os.path.join(run, 'frames_09.csv'))
r = T.t7(p)
check('T7 without ctx reads frames_09.csv when it is the only list', r[0] and r[1] == 4 * N_PER_FRAME, r)
write_list(os.path.join(run, 'frames_09.csv'), rows[:-1])
r = T.t7(p)
check('T7: rows of a frame the list does not hold fail', not r[0] and r[1] == N_PER_FRAME and 'not in frames_09.csv' in r[2], r)
os.remove(os.path.join(run, 'frames_09.csv'))
r, r2 = T.t7(p), T.t7(p, frames_csv=os.path.join(run, 'frames_07.csv'))
check('T7: no frame list fails, given or not', not r[0] and not r2[0] and 'frame list missing' in r[2] + r2[2], (r, r2))

# ---- 4. what this host cannot read; targets off the map; entries no longer listed
run, rows, maps = cell('elsewhere')
fl = os.path.join(run, 'frames_07.csv')
p = table(run, rows, first_frame(rows))                              # the V rows are wrong, the I rows right
hidden = {S: m + '.hidden' for S, m in maps.items()}
real = T.node_local_elsewhere
os.rename(maps['V'], hidden['V'])
r = T.t7(p, frames_csv=fl)
check('T7: a map missing on every host fails', not r[0] and 'missing beam map' in r[2], r)
T.node_local_elsewhere = lambda path: 'lwacalim07' if path == maps['V'] else None
r = T.t7(p, frames_csv=fl)
check('T7: a map node-local to another host is counted, not failed; the rows of the other map are compared',
      r[0] and r[1] == 2 * N_PER_FRAME and '1 maps not checkable here (node-local to another host)' in r[2], r)
os.rename(hidden['V'], maps['V'])
os.rename(maps['I'], hidden['I'])
T.node_local_elsewhere = lambda path: 'lwacalim07' if path == maps['I'] else None
r = T.t7(p, frames_csv=fl)
check('T7: with the Stokes I map on another host the wrong Stokes V rows still fail', not r[0] and r[1] == IN_MAP * len(DATES), r)
T.node_local_elsewhere = real
run, rows, maps = cell('unlisted')
p = table(run, rows, own(rows))
full = T._list_positions
T._list_positions = lambda: {k: v for k, v in full().items() if k[1] != 'T2'}
r = T.t7(p, frames_csv=os.path.join(run, 'frames_07.csv'))
p = table(run, rows, first_frame(rows))
r2 = T.t7(p, frames_csv=os.path.join(run, 'frames_07.csv'))
T._list_positions = full
check('T7: an entry no longer in the sample lists is looked up at its printed position (and still fails on the wrong map)',
      r[0] and '; 4 at the printed position (entry no longer in the lists)' in r[2] and not r2[0]
      and r2[1] == IN_MAP * len(DATES), (r, r2))

# ---- 5. mutants of the test itself: each must be noticed by the cases of 1. and 2.
SRC = inspect.getsource(T._t7)
MUTANTS = [
    ('the map of the cell\'s first frame', 'by_map.setdefault(p, []).append(k)',
     'by_map.setdefault(next(iter(named.values())), []).append(k)', 'map of the first frame'),
    ('the Stokes swapped', 'by_map.setdefault(p, []).append(k)',
     "by_map.setdefault(named[k[:3] + ('V' if k[3] == 'I' else 'I',)], []).append(k)", 'Stokes swapped'),
    ('the tolerance widened to 0.05', "if '%.4f' % v != r[7] and", 'if not (abs(v - float(r[7])) <= 0.05 or v != v) and',
     'map of the first frame'),
    ('a sample: the rows of the first frame only', 'for k in sorted(rows):', 'for k in sorted(rows)[:1]:', 'map of the first frame')]
for name, old, new, case in MUTANTS:
    assert SRC.count(old) == 1, 'mutant pattern %r must occur exactly once in _t7' % old
    ns = dict(vars(T))
    exec(compile(SRC.replace(old, new), '_t7 mutant', 'exec'), ns)   # noqa: S102 - the mutated function in a copy of its module
    wrong = tables(lambda p, ctx: ns['_t7'](p, T._table(p), ctx))
    check('mutant "%s" is noticed (%s: %s)' % (name, case, ', '.join(sorted(wrong)) or 'nothing'), case in wrong, wrong)

shutil.rmtree(SCRATCH, ignore_errors=True)
print('%d failed' % len(FAILS) if FAILS else 'all passed')
sys.exit(1 if FAILS else 0)
