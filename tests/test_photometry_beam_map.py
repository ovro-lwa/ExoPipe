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
  4. the map is identified by its content (the review of 2026-12-22): with tables that AGREE with the file on disk, it fails when
     that file holds the Robust -0.75 map under the Robust 0 name, another LST's or band's map, no robust weighting, or not the
     bytes whose sha1 the unit recorded before its engine started; a map with NaN at the targets or at one target, a target
     outside the map, a map this host cannot read (another host's disk) and a table without rows fail too; an entry no longer in
     the sample lists is looked up at its printed position;
  5. mutants of _t7 (the map of the cell's first frame, the Stokes swapped, the tolerance widened to 0.05, a sample of the
     first frame only, positions without a value skipped, the header or the sha1 not compared, a map that cannot be read
     skipped) each let at least one wrong table through or refuse the right one: the assertions above notice each.
Data-free: the sample lists and the exclusion list are replaced. Run: python tests/test_photometry_beam_map.py
"""
import csv
import gzip
import hashlib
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
RA0, DEC0, NPIX, CD = 157.5, 49.8, 200, 0.05                         # deg (the middle of LST 10h), deg, pixels, deg / pixel
TARGETS = [('HWJ', 'T%d' % i, RA0 + a, DEC0 + b) for i, (a, b) in enumerate(
    ((0.0, 0.0), (1.4315001, 0.3287), (-1.422896123, -0.34941617), (2.5, -2.25), (-3.1, 2.75)))]
OUTSIDE = ('10pc', 'off the map', RA0 + 7.2, DEC0)                   # < 25 px from the map edge: the engine prints pb nan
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


def map_header(S, lst=LST, band=BAND):
    """The header of a deep beam map as masters writes it: centered on the middle of its LST hour, with its robust weighting.
    Of another ``lst`` the pixel grid stays on the targets, so that only the cards tell the maps apart."""
    h = fits.Header()
    ra = (int(lst[:2]) + 0.5) * 15.0
    shift = (RA0 - ra) * np.cos(np.radians(DEC0)) / CD
    for k, v in (('CTYPE1', 'RA---SIN'), ('CTYPE2', 'DEC--SIN'), ('CRVAL1', ra), ('CRVAL2', DEC0), ('CRPIX1', NPIX / 2 + 0.5 + shift),
                 ('CRPIX2', NPIX / 2 + 0.5), ('CDELT1', -CD), ('CDELT2', CD), ('CUNIT1', 'deg'), ('CUNIT2', 'deg'),
                 ('PBROBUST', T.PB_MAP_ROBUST[S]), ('PBWINDOW', T.PB_MAP_WINDOW),
                 ('PRODNAME', '%s_I_deep_Taper_Robust%+.2f_shflux_dewarped_aligned_coadd_LST%s_20990101-20990102_N002.fits' % (
                     band, float(T.PB_MAP_ROBUST[S]), lst))):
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
        fits.writeto(maps[S], g.astype(np.float32), map_header(S))
    rows = [dict(lst=LST, band=BAND, date=d, stokes=S, path='%s/%s_%s.fits' % (run, d, S), pb_path=maps[(listed or {}).get(S, S)],
                 parent_path='', weights_path='', thermnoi='') for S in 'IV' for d in DATES]
    write_list(os.path.join(run, 'frames_07.csv'), rows)
    return run, rows, maps


def write_list(path, rows):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(CFG.photometry_frames.FRAME_LIST_COLUMNS))
        w.writeheader()
        w.writerows(rows)


def table(run, rows, pick, edit=None, targets=TARGETS):
    """out/forced_000.csv.gz as the engine prints it, the beam map of frame row ``r`` = pick(r); ``edit`` changes printed rows."""
    H = list(T.FORCED_COLUMNS) + list(T.RADIO_COLUMNS) + list(T.ENTRY_COLUMNS)
    out = []
    for r in rows:
        for tag, nm, ra, dec in targets:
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


def sha1_of(maps):
    return {p: hashlib.sha1(open(p, 'rb').read()).hexdigest() for p in maps.values()}


def rewrite(S, header=None, edit=None):
    """prep for tables(): the beam map of Stokes ``S`` replaced under its own name, before the table is made from it."""
    def fn(maps):
        d, h = fits.getdata(maps[S]).astype(np.float32), fits.getheader(maps[S])
        fits.writeto(maps[S], edit(d) if edit else d, header if header is not None else h, overwrite=True)
    return fn


def nan_at(target):
    def fn(d):
        x, y = WCS(map_header('V')).celestial.world_to_pixel_values(target[2], target[3])
        d[int(round(float(y))), int(round(float(x)))] = np.nan
        return d
    return fn


N_PER_FRAME = len(TARGETS)


def tables(t7):
    """{case: failure text} of the cases of one cell, judged by ``t7`` (path, ctx) -> (passed, value, detail). Empty = all as
    they must be. The same cases judge the shipped _t7 and each mutant."""
    wrong = {}

    def expect(case, pick, passed, value, edit=None, prep=None, after=None, sha1=None, said='', targets=TARGETS):
        """``prep`` changes the maps before the table is made from them, ``after`` once it is made; ``sha1`` (maps) -> the
        digests the unit recorded; ``said``: what the detail must hold."""
        run, rows, maps = cell(tempfile.mktemp(prefix='c_', dir='').lstrip('/'))
        if prep:
            prep(maps)
        p = table(run, rows, pick(rows), edit, targets)
        ctx = dict(frames_csv=os.path.join(run, 'frames_07.csv'))
        if sha1:
            ctx['pb_sha1'] = sha1(maps)
        if after:
            after(maps)
        try:
            got = t7(p, ctx)
        except Exception as e:                                       # noqa: BLE001 - validate.run records it as a failure
            got = (False, None, '%s: %s' % (type(e).__name__, e))
        if (got[0], got[1]) != (passed, value) or said not in got[2]:
            wrong[case] = 'expected %s %s %r, got %s' % (passed, value, said, got)
        t6 = T.t6(p)
        if not t6[0]:
            wrong[case + ' (T6)'] = t6[2]
        shutil.rmtree(run)
    nd = len(DATES)
    n = N_PER_FRAME * nd                                             # rows of one Stokes
    expect('right maps', own, True, 2 * n, said='sha1 not compared (no record given)')
    expect('right maps, sha1 recorded', own, True, 2 * n, sha1=sha1_of, said='sha1 = the one recorded before the engine started')
    expect('map of the first frame', first_frame, False, n)
    expect('Stokes swapped', swapped, False, 2 * n)
    for k in (0, 2 * n - 2):                                         # an I row of the first frame, a V row of the last
        expect('row %d one unit off in the 4th decimal' % k, own, False, 1, set_pb(k, lambda s: '%.4f' % (float(s) + 1e-4)))
    # a map value 1e-7 under a rounding tie prints 0.8312: 0.8313 is 5.01e-5 off, which only a row at its printed position may be
    expect('a tie rounded the other way', own, False, 1, set_pb(2 * n - 1, lambda s: '0.8313'),
           prep=rewrite('V', edit=lambda d: d * 0 + np.float32(0.8312499)), said='pb 0.8313, map 0.8312')
    expect('one row printed with 1 decimal', own, False, 1, set_pb(3, lambda s: '%.1f' % float(s)))
    # by content: the table agrees with the file on disk in every row (n_bad 0 where only the identity is wrong)
    expect('Robust -0.75 map under the Robust 0 name', own, False, 0, prep=lambda m: shutil.copyfile(m['I'], m['V']),
           said="PBROBUST '-0.75', not '0'")
    no_robust = map_header('V')
    del no_robust['PBROBUST']
    expect('no robust weighting in the header', own, False, 0, prep=rewrite('V', no_robust), said='PBROBUST None')
    expect('map of another LST', own, False, 0, prep=rewrite('V', map_header('V', lst='09h')), said='CRVAL1 142.5')
    expect('map of another band', own, False, 0, prep=rewrite('V', map_header('V', band='55MHz')), said='is not of 10h 46MHz')
    expect('sha1 of another file', own, False, 0, sha1=sha1_of, after=rewrite('V', edit=lambda d: d + np.float32(1e-7)),
           said='is not the file the unit recorded before its engine started')
    expect('sha1 recorded for one map only', own, False, 0, sha1=lambda m: sha1_of({'I': m['I']}),
           said='is not the file the unit recorded before its engine started')
    expect('NaN everywhere in one map', own, False, n, prep=rewrite('V', edit=lambda d: d * np.nan),
           said='has no value at %d of %d rows' % (n, n))
    expect('NaN at one target of one map', own, False, nd, prep=rewrite('V', edit=nan_at(TARGETS[3])),
           said='has no value at %d of %d rows' % (nd, n))
    expect('a target outside the map', own, False, 2 * nd, targets=TARGETS + [OUTSIDE], said='outside the map')
    expect('a map gone', own, False, n, after=lambda m: os.remove(m['V']), said='%d rows not compared: beam map' % n)
    return wrong


# ---- 0. the synthetic maps differ as the real ones do: by more than the printing, by less than a tolerance of 0.05
run, rows, maps = cell('maps')
dev = [abs(pb_at(maps['V'], ra, dec) - pb_at(maps['I'], ra, dec)) for _, _, ra, dec in TARGETS]
check('synthetic cell: the two maps differ by 0.005 to 0.03 at every target', 0.005 < min(dev) and max(dev) < 0.03, dev)

# ---- 1., 2. the shipped test on right and wrong tables
wrong = tables(lambda p, ctx: T.t7(p, **ctx))
check('T7: the right table passes on every target row; the first frame\'s map fails exactly the Stokes V rows, swapped Stokes '
      'fail every row, one row 0.0001 off, a tie rounded the other way or printed with 1 decimal fails; a table that agrees '
      'with the wrong file fails by the '
      'file\'s robust weighting, LST, band or sha1; NaN, a target outside the map and a map gone fail; T6 passes all of them',
      not wrong, wrong)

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

# ---- 3b. a cell with the empirical beam (Gregg 2026-12-29): Stokes V has a map of its own, a forced value is divided by the map
# times the smearing loss of a peak beside it
from exopipe.phase3.lib.masters import pb_apply as PBA                  # noqa: E402
from exopipe.phase3.lib.photometry import beam_map                      # noqa: E402


def empirical(name, listed_v='V', edit=None):
    run, rows, maps = cell(name)
    cf, loss = os.path.dirname(maps['I']), {'R0': 0.97, 'R075': 0.91}
    new = {'I': maps['I'], 'V': os.path.join(cf, PBA.deep_pb_name(BAND, 'R0', 'V'))}
    for p, src, st in ((maps['I'], maps['I'], 'I'), (maps['V'], maps['I'], 'I'), (new['V'], maps['V'], 'V')):
        d, h = (np.squeeze(fits.getdata(src)) * (0.98 if p == maps['V'] else 1)).astype(np.float32), map_header('I' if p == maps['I'] else 'V')
        h['PBSMEAR'], h['PBSTOKES'], h['PBRESID'] = False, st, 'v-test'
        fits.writeto(p + '.new', d, h)
    for p in (maps['I'], maps['V'], new['V']):
        os.replace(p + '.new', p)
    true = {}
    for S, rob in (('I', 'R075'), ('V', 'R0')):
        h = fits.getheader(new[S])
        h['PBSMEAR'] = True
        k = os.path.join(cf, PBA.peak_pb_name(BAND, rob))
        fits.writeto(k, np.full((NPIX, NPIX), loss[rob], np.float32), h)
        true[S] = os.path.join(run, 'divisor_%s.fits' % S)
        fits.writeto(true[S], PBA.peak_beam(new[S]), h)
    for r in rows:
        r['pb_path'] = new[r['stokes']] if r['stokes'] == 'I' or listed_v == 'V' else maps['V']
    write_list(os.path.join(run, 'frames_07.csv'), rows)
    if edit:
        edit(cf)
    return run, rows, new, true


def read_with(new):
    return {p: hashlib.sha1(open(p, 'rb').read()).hexdigest() for m in new.values() for p in [m] + beam_map.companions(m, fits.getheader(m))}


run, rows, new, true = empirical('empirical')
fl, sh = os.path.join(run, 'frames_07.csv'), read_with(new)
good = table(run, rows, lambda r: true[r['stokes']])
r, f3 = T.t7(good, frames_csv=fl, pb_sha1=sh), T.fl3_pb(fl)
check('empirical beam: V rows on PB_deep_V, every row divided by map x smearing loss passes T7; FL3 passes; five files are recorded',
      r[0] and r[1] == 4 * N_PER_FRAME and f3[0] and len(sh) == 5, (r, f3, sorted(sh)))
r = T.t7(good, frames_csv=fl, pb_sha1={p: ('0' * 40 if 'PB_peak_R075' in p else s) for p, s in sh.items()})
check('empirical beam: a smearing map changed since the engine started fails T7', not r[0] and 'PB_peak_R075' in r[2], r)
r = T.t7(table(run, rows, lambda r: new[r['stokes']]), frames_csv=fl)
check('empirical beam: rows divided by the map without the smearing loss fail T7', not r[0] and r[1] == 4 * N_PER_FRAME, r)
run, rows, new, true = empirical('empirical_old_v', listed_v='I')
r, f3 = T.t7(table(run, rows, own(rows)), frames_csv=os.path.join(run, 'frames_07.csv')), T.fl3_pb(os.path.join(run, 'frames_07.csv'))
check('empirical beam: V rows on the Stokes I map of such a cell fail T7 and FL3', not r[0] and not f3[0] and
      'Stokes V needs PB_deep_V_%s' % BAND in r[2] and 'Stokes V needs PB_deep_V_%s' % BAND in f3[2], (r, f3))
run, rows, new, true = empirical('empirical_no_loss', edit=lambda cf: os.remove(os.path.join(cf, PBA.peak_pb_name(BAND, 'R0'))))
r, f3 = T.t7(table(run, rows, lambda r: true[r['stokes']]), frames_csv=os.path.join(run, 'frames_07.csv')), T.fl3_pb(os.path.join(run, 'frames_07.csv'))
check('empirical beam: without the smearing map T7 and FL3 fail', not r[0] and not f3[0] and 'no divisor for' in r[2] and 'without' in f3[2], (r, f3))
def staged(name, new_beam):
    """The files under the stage directory after the copy of what the frame list names and stage_with_beam_maps, with the record."""
    from exopipe.phase3.lib.photometry import steps_deep as SD
    run, rows, maps = empirical(name)[:3] if new_beam else cell(name)
    stg, copied, meta = os.path.join(run, 'stage'), [], {}

    def copy(h, lst, dst, u, r):
        for p in open(lst).read().split() if isinstance(lst, str) else lst:
            os.makedirs(os.path.dirname(dst + p), exist_ok=True)
            shutil.copy(p, dst + p)
            copied.append((h, os.path.basename(p)))
    named = sorted({r['pb_path'] for r in rows})
    copy('node', named, stg, None, None)
    unit = type('U', (), dict(meta=meta, refuse=lambda self, why: (_ for _ in ()).throw(RuntimeError(why))))()
    real, SD.copy_from, logs, SD.K.logs_dir = SD.copy_from, copy, SD.K.logs_dir, lambda r: run
    try:
        SD.stage_with_beam_maps({'node': named}, [dict(r, pb_path=stg + r['pb_path']) for r in rows], stg, unit, None)
    finally:
        SD.copy_from, SD.K.logs_dir = real, logs
    return stg, named, copied[len(named):], meta


stg, named, extra, meta = staged('stage_new', True)
check('staging: with the maps of the empirical beam the Robust 0 map and both smearing maps are copied, and the copies give the divisor',
      sorted(extra) == [('node', n % BAND) for n in ('PB_deep_%s.fits', 'PB_peak_%s.fits', 'PB_peak_R075_%s.fits')]
      and len(meta['with_beam_maps']) == 3 and all(np.array_equal(PBA.peak_beam(stg + p), PBA.peak_beam(p)) for p in named), (extra, meta))
check('staging: nothing more is copied with maps before that beam', staged('stage_old', False)[2:] == ([], {}))
check('a cell before that beam: nothing is read with its maps', all(beam_map.companions(p, fits.getheader(p)) == [] for p in cell('before')[2].values()))

# ---- 4. what this host cannot read, a table without rows, entries no longer listed
run, rows, maps = cell('elsewhere')
fl = os.path.join(run, 'frames_07.csv')
p = table(run, rows, first_frame(rows))                              # the V rows are wrong, the I rows right
real = T.node_local_elsewhere
T.node_local_elsewhere = lambda path: 'lwacalim07' if path in maps.values() else None
for S in 'VI':
    os.rename(maps[S], maps[S] + '.hidden')
    r = T.t7(p, frames_csv=fl)
    want = N_PER_FRAME * len(DATES) * (1 if S == 'V' else 2)
    check('T7: %s on another host\'s disk: its rows are not compared, and that fails (until 2026-12-22 a table with wrong Stokes V '
          'rows passed so)' % ('the Stokes V map' if S == 'V' else 'both maps'),
          not r[0] and r[1] == want and '%d rows not compared: beam map' % (N_PER_FRAME * len(DATES)) in r[2], r)
T.node_local_elsewhere = real
run, rows, maps = cell('norows')
p = table(run, rows, own(rows), targets=[])
r = T.t7(p, frames_csv=os.path.join(run, 'frames_07.csv'))
check('T7: a table without a target row fails', not r[0], r)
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
      and r2[1] == N_PER_FRAME * len(DATES), (r, r2))

# ---- 5. mutants of the test itself: each must be noticed by the cases of 1. and 2.
SRC = inspect.getsource(T._t7)
MUTANTS = [
    ('the map of the cell\'s first frame', 'by_map.setdefault((p,) + k[:2]', 'by_map.setdefault((next(iter(named.values())),) + k[:2]',
     'map of the first frame'),
    ('the Stokes swapped', 'by_map.setdefault((p,) + k[:2]',
     "by_map.setdefault((named[k[:3] + ('V' if k[3] == 'I' else 'I',)],) + k[:2]", 'Stokes swapped'),
    ('the last digit free for every row', '(a[2] or not (len(r[7]', '(not (len(r[7]', 'a tie rounded the other way'),
    ('the tolerance widened to 0.05', "'%.4f' % v != r[7] and", 'abs(v - float(r[7])) > 0.05 and', 'map of the first frame'),
    ('a sample: the rows of the first frame only', 'for k in sorted(rows):', 'for k in sorted(rows)[:1]:', 'map of the first frame'),
    ('positions without a value skipped', 'if not np.isfinite(v)]', 'if False]', 'a target outside the map'),
    ('the header of the map not compared', 'why, w = _map_identity(h[0].header, lst, band, S),', "why, w = '',",
     'Robust -0.75 map under the Robust 0 name'),
    ('the sha1 of the map not compared', 'if sha1 is not None and hashlib', 'if False and hashlib', 'sha1 of another file'),
    ('a map that cannot be read skipped', "bad.append('%s: %d rows not compared", "str('%s: %d rows not compared", 'a map gone')]
for name, old, new, case in MUTANTS:
    assert SRC.count(old) == 1, 'mutant pattern %r must occur exactly once in _t7' % old
    ns = dict(vars(T))
    exec(compile(SRC.replace(old, new), '_t7 mutant', 'exec'), ns)   # noqa: S102 - the mutated function in a copy of its module
    wrong = tables(lambda p, ctx: ns['_t7'](p, T._table(p), ctx))
    check('mutant "%s" is noticed (%s: %s)' % (name, case, ', '.join(sorted(wrong)) or 'nothing'), case in wrong, wrong)

shutil.rmtree(SCRATCH, ignore_errors=True)
print('%d failed' % len(FAILS) if FAILS else 'all passed')
sys.exit(1 if FAILS else 0)
