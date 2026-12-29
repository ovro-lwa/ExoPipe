#!/usr/bin/env python3
"""Tests of the co-add version with one number per LST hour and band (R-GREGG-20261229-FLUX-SCALE-AND-PRIMARY-BEAM-REDESIGN-
APPROVED): data-free, small images in a temporary directory, under a minute.

    /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_coadd_numbers.py

T1 tables: a repeated hour and band, a value that is not usable, two versions, no version and a draft refuse.
T2 subbands: Stokes I x number in every pixel; V - L x I in the listed subband only, the others x number; the cards.
T3 a wideband is the weighted mean of its new members, also on two grids; its number is measured; its own dewarp cards go.
T4 the content test refuses a changed pixel, a member that was not used, and a leakage map in the wrong subband.
T5 the maker refuses an input with a number, an existing cell, a missing member, the installed root as output; a refused cell
   never gets the name coadd_final.
T7 weights.csv goes with the cell, admissions.csv (md5 of the old pixels) does not; an installed cell without weights.csv refuses.
T9 a dewarp accepted for a new cell (coadd_dewarp.py): I by the pipeline's own step, V with the same field; what must be refused.
T10 the blank rim of a wideband at the horizon.
T6 a file of the new version is refused by code that asks for the installed FLUXVER; pixel_factor contains the number.
"""
import os
import shutil
import sys
import tempfile

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.common import phase2_config as cfg                                    # noqa: E402
from exopipe.phase3.core.products import build_name, write_standard_header         # noqa: E402
from exopipe.phase3.lib.masters import coadd_numbers as C, flux_correction as FC   # noqa: E402
from exopipe.phase3.lib.masters import membership, pb_apply as PB                  # noqa: E402

TMP = tempfile.mkdtemp(prefix='coadd_numbers_')
SRC, LST = f'{TMP}/src', '09h'
NUM = {b: 0.8 + 0.02 * k for k, b in enumerate(cfg.ALL_SUBBANDS)}
LEAK = (2, 0.9, [0.02, 0.01, -0.03, 0.02, 0.0, -0.01])
FAILED = []


def check(name, ok, note=''):
    print(('PASS ' if ok else 'FAIL ') + name + (f'  {note}' if note else ''))
    if not ok:
        FAILED.append(name)


def refuses(fn, word=''):
    try:
        fn()
    except RuntimeError as e:
        return word in str(e)
    return False


def sky(n, cd, seed, bright):
    """A SIN image of 70 Gaussians at fixed places in the sky; NaN outside it."""
    y, x = np.mgrid[:n, :n]
    l, m = (x - n // 2) * np.radians(cd), (y - n // 2) * np.radians(cd)
    pos = np.random.RandomState(1).uniform(-0.6, 0.6, (70, 2))
    d = np.random.RandomState(seed).normal(0, 0.05, (n, n))
    for a, b in pos:
        d += bright * np.exp(-((l - a) ** 2 + (m - b) ** 2) / 2 / 0.02 ** 2)
    d[np.hypot(l, m) > 1] = np.nan
    return d


def cell(scope, n, cd, level, extra=None, root=SRC):
    folder = f'{root}/{LST}_{scope}/{C.DONE}'
    os.makedirs(folder)
    for f in ('weights.csv', 'admissions.csv'):
        with open(f'{folder}/{f}', 'w') as fh:
            fh.write(f'date,weight\n2024-12-18,{scope}\n')
    for k, v in enumerate(C.I_IMAGES + (C.V_IMAGE,)):
        d = sky(n, cd, hash_(scope) + k, level * (0.02 if v == C.V_IMAGE else 40.0))
        h = fits.Header()
        for i, (t, c0) in enumerate((('RA---SIN', 142.5), ('DEC--SIN', 37.2158)), 1):
            h[f'CTYPE{i}'], h[f'CRVAL{i}'], h[f'CRPIX{i}'], h[f'CDELT{i}'], h[f'CUNIT{i}'] = t, c0, n // 2 + 1, (-cd, cd)[i - 1], 'deg'
        h['BMAJ'], h['BMIN'], h['BPA'], h['BUNIT'] = 0.5, 0.4, 10.0, 'JY/BEAM'
        path = f'{folder}/{v}_{scope}.fits'
        fits.writeto(path, d.astype(np.float32), h)
        write_standard_header(path, scope=scope, stokes=v[0], start='2024-12-18T11:02:50', end='2025-04-21T03:55:14', time_basis='coadd-span',
                              thermnoi=0.05, imgrms=0.05, extra={'FLUXVER': membership.REQUIRED_FLUXVER, 'SHSCALE': 0.99, 'FLUXCORR': 1.03,
                                                                 'FLUXBAKE': True, **(extra or {})})
        _i, _deep, taper, rob = v.split('_')
        proc = ['shflux'] + ['mdewarp'] * bool(extra and extra.get('MDWARP')) + ['dewarped', 'aligned', 'coadd']
        fits.setval(path, 'PRODNAME', value=build_name(scope, v[0], 'deep', taper, {'R075': -0.75, 'R0': 0.0}[rob], proc, lst=LST,
                                                       date_start='20241218', date_end='20250421', n_epochs=9))


def named(path):
    """the product name says 'mdewarp' exactly when the header says that the image had the master dewarp"""
    h = fits.getheader(path)
    return ('_mdewarp_' in h['PRODNAME']) == (h.get('MDWARP') is True) and h['PRODNAME'].endswith('aligned_coadd_LST09h_20241218-20250421_N009.fits')


def hash_(scope):
    return 10 * (list(cfg.ALL_SUBBANDS) + list(C.BANDS) + ['Full']).index(scope)


def table(name, rows):
    path = f'{TMP}/{name}'
    with open(path, 'w') as f:
        f.write('\n'.join(rows) + '\n')
    return path


def numbers_table(name='n.csv', version='v-test', drop=(), more=()):
    return table(name, ['lst,band,number,number_err,version'] + [f'{LST},{b},{NUM[b]},0.01,{version}' for b in NUM if b not in drop] + list(more))


def leak_table(name='l.csv', version='l-test', bands=('32MHz',), coef=LEAK[2]):
    return table(name, ['band,degree,rmax,coefficients,version'] + [f"{b},2,0.9,{' '.join(map(str, coef))},{version}" for b in bands])


def make(dst, *scopes, numbers=None, leakage=None, src=SRC, more=()):
    return C.main([src, dst, LST, '--numbers', numbers or numbers_table(), '--leakage', leakage or leak_table(), '--work', f'{TMP}/work', *more,
                   '--scopes', *scopes])


def pix2(root, scope, v, folder):
    return fits.getdata(f'{root}/{LST}_{scope}/{folder}/{v}_{scope}.fits').astype(np.float64)


def pix(root, scope, v):
    p = f'{root}/{LST}_{scope}/{C.DONE}/{v}_{scope}.fits'
    return fits.getheader(p), fits.getdata(p).astype(np.float64)


def main():
    weights = {b: 1.0 + 0.3 * k for k, b in enumerate(cfg.ALL_SUBBANDS)}
    PB.subband_weights = lambda *a, **k: (dict(weights), [], [])
    PB.constituent_dates = lambda path: ['2024-12-18']
    grid = {'Red': (201, 0.55), 'Green': (241, 0.46), 'Blue': (301, 0.37)}
    for band, (n, cd) in grid.items():
        for s in cfg.SUBBAND_BANDS[band]:
            cell(s, n, cd, 1.0, {'MDWARP': True, 'MDWNANC': 700, 'MDWDATE': '2026-10-04T00:00:00Z'} if s == '36MHz' else None)
        cell(band, n, cd, 0.97, {'MDWARP': True, 'MDWNANC': 800} if band == 'Red' else None)
    cell('Full', *grid['Blue'], 1.0)

    ok = numbers_table()
    check('T1 a table is read', C.read_numbers(ok)[0][(LST, '50MHz')] == (NUM['50MHz'], 0.01))
    check('T1 repeated', refuses(lambda: C.read_numbers(numbers_table('a.csv', more=[f'{LST},50MHz,1,0.01,v-test'])), 'REFUSING'))
    check('T1 not finite', refuses(lambda: C.read_numbers(numbers_table('b.csv', drop=['50MHz'], more=[f'{LST},50MHz,nan,0.01,v-test'])), 'REFUSING'))
    check('T1 two versions', refuses(lambda: C.read_numbers(numbers_table('c.csv', drop=['50MHz'], more=[f'{LST},50MHz,1,0.01,v-2'])), '2 versions'))
    check('T1 no version', refuses(lambda: C.read_numbers(numbers_table('d.csv', version='')), 'none named'))
    draft = numbers_table('e.csv', version='v1-Draft')
    check('T1 draft', refuses(lambda: C.read_numbers(draft), 'draft') and C.read_numbers(draft, True)[1] == 'v1-Draft')
    check('T1 leakage: draft, wrong count, not finite',
          refuses(lambda: C.read_leakage(leak_table('f.csv', version='draft-1')), 'draft') and refuses(lambda: C.read_leakage(leak_table('g.csv', coef=[1, 2])))
          and refuses(lambda: C.read_leakage(leak_table('h.csv', coef=[np.nan] * 6))))

    dst = f'{TMP}/dst'
    make(dst, *cfg.ALL_SUBBANDS)
    for v in C.I_IMAGES:
        check(f'T2 {v} x number', all(np.allclose(pix(dst, s, v)[1], pix(SRC, s, v)[1] * NUM[s], rtol=2e-7, atol=0, equal_nan=True) for s in cfg.ALL_SUBBANDS))
    (h, a), (_, i), (g, b) = pix(SRC, '32MHz', C.V_IMAGE), pix(SRC, '32MHz', C.V_PARENT), pix(dst, '32MHz', C.V_IMAGE)
    n, cd = a.shape[0], abs(h['CDELT1'])
    y, x = np.mgrid[:n, :n]
    l, m = -(x - n // 2) * np.radians(cd), (y - n // 2) * np.radians(cd)
    r = np.hypot(l, m)
    c = LEAK[2]
    L = C.leakage_map(h, a.shape, *LEAK)
    check('T2 the leakage map is not zero and is its constant term at the center', abs(L[n // 2, n // 2] - c[0]) < 1e-12 and np.nanmax(np.abs(L[r < 0.9])) > 0.02)
    check('T2 V at 32 MHz = (V - L x I) x number', np.allclose(b, (a - L * i) * NUM['32MHz'], atol=1e-6, equal_nan=True) and g['LEAKVER'] == 'l-test')
    check('T2 V elsewhere x number', all(np.allclose(pix(dst, s, C.V_IMAGE)[1], pix(SRC, s, C.V_IMAGE)[1] * NUM[s], rtol=2e-7, atol=0, equal_nan=True)
                                         and 'LEAKVER' not in pix(dst, s, C.V_IMAGE)[0] for s in cfg.ALL_SUBBANDS if s != '32MHz'))
    h = pix(dst, '50MHz', 'I_deep_Taper_R075')[0]
    check('T2 cards', h[C.CARD] == round(NUM['50MHz'], 6) and h[C.CARD_VER] == 'v-test' and abs(h['THERMNOI'] - 0.05 * NUM['50MHz']) < 1e-6
          and abs(h['IMGRMS'] - 0.05 * NUM['50MHz']) < 1e-6 and h['SHSCALE'] == 0.99 and h['FLUXCORR'] == 1.03)

    make(dst, *C.BANDS)
    for band in C.BANDS:
        w = np.array([weights[s] for s in cfg.SUBBAND_BANDS[band]])
        ok = all(np.allclose(pix(dst, band, v)[1], sum(q * pix(dst, s, v)[1] for q, s in zip(w / w.sum(), cfg.SUBBAND_BANDS[band])), atol=2e-5, equal_nan=True)
                 for v in C.I_IMAGES + (C.V_IMAGE,))
        want = float(np.sum(w * [NUM[s] for s in cfg.SUBBAND_BANDS[band]]) / w.sum() / 0.97)
        check(f'T3 {band} = weighted mean of its members; number measured', ok and abs(pix(dst, band, C.V_IMAGE)[0][C.CARD] / want - 1) < 0.005,
              f'{pix(dst, band, C.V_IMAGE)[0][C.CARD]} against {want:.4f}')
    check('T3 dewarp cards of its own gone', not [k for k in pix(dst, 'Red', 'I_deep_Taper_R0')[0] if k.startswith('MDW')])
    check('T3 names: without its own dewarp, without the word; a subband dewarped before keeps it',
          all(named(p) for b in ('Red', '36MHz', '23MHz') for v in C.IMAGES['IV'] for p in [next(q for q in (f'{dst}/{LST}_{b}/{d}/{v}_{b}.fits' for d in (C.DONE, C.I_ONLY)) if os.path.exists(q))])
          and '_mdewarp_' in fits.getheader(f'{SRC}/{LST}_Red/{C.DONE}/I_deep_Taper_R0_Red.fits')['PRODNAME'])
    make(dst, 'Full')
    w = {b: sum(weights[s] for s in cfg.SUBBAND_BANDS[b]) for b in C.BANDS}
    want = sum(w[b] * np.sum([weights[s] * NUM[s] for s in cfg.SUBBAND_BANDS[b]]) / w[b] for b in C.BANDS) / sum(w.values())
    check('T3 Full on two other grids; level', abs(pix(dst, 'Full', 'I_deep_Taper_R0')[0][C.CARD] / want - 1) < 0.02)

    num, leak = C.read_numbers(numbers_table())[0], C.read_leakage(leak_table())[0]

    def changed(scope, fn, lk=leak, nm=num):
        """The content test on a copy of a cell, under the unchecked name, after fn changed it."""
        t = f'{TMP}/t'
        shutil.rmtree(t, ignore_errors=True)
        shutil.copytree(dst, t)
        os.rename(f'{t}/{LST}_{scope}/{C.DONE}', f'{t}/{LST}_{scope}/{C.NEW}')
        fn(t)
        return lambda: C.content_test(SRC, t, LST, scope, nm, lk)

    def poke(path, value):
        def fn(t):
            with fits.open(f'{t}/{path}', mode='update', memmap=False) as f:
                f[0].data[120, 110] = value
        return fn
    clean = lambda t: None
    check('T4 passes as written', all(changed(s, clean)() for s in ('50MHz', '32MHz', 'Red', 'Full')))
    for s in ('50MHz', 'Green', 'Full'):
        check(f'T4 one changed pixel, {s}', refuses(changed(s, poke(f'{LST}_{s}/{C.NEW}/I_deep_NoTaper_R0_{s}.fits', 9.0)), 'differ'))
    check('T4 one pixel blank', refuses(changed('Green', poke(f'{LST}_Green/{C.NEW}/I_deep_NoTaper_R0_Green.fits', np.nan)), 'NaN'))
    check('T4 a member that is not the one used', refuses(changed('Green', poke(f'{LST}_50MHz/{C.DONE}/I_deep_Taper_R0_50MHz.fits', 90.0)), 'differ'))
    check('T4 leakage map of another subband', refuses(changed('36MHz', clean, {'36MHz': LEAK}), 'differ') and refuses(changed('32MHz', clean, {}), 'differ'))
    check('T4 another number', refuses(changed('50MHz', clean, leak, {**num, (LST, '50MHz'): (1.0, 0.01)}), 'differ'))

    check('T5 the cell exists', refuses(lambda: make(dst, '50MHz'), 'overwrite'))
    check('T5 output = installed root', refuses(lambda: make(SRC, '50MHz'), 'root of its own') and refuses(lambda: make(f'{SRC}/new', '50MHz'), 'root of its own'))
    check('T5 an input that has the number', refuses(lambda: make(f'{TMP}/twice', '50MHz', src=dst), 'REFUSING'))
    check('T5 a missing member', refuses(lambda: make(f'{TMP}/lonely', 'Red'), 'members missing'))
    check('T5 a missing number', refuses(lambda: make(f'{TMP}/x', '50MHz', numbers=numbers_table('m.csv', drop=['18MHz'])), 'no number'))
    check('T5 a draft', refuses(lambda: make(f'{TMP}/x', '50MHz', numbers=draft), 'draft'))
    real, C.content_test = C.content_test, lambda *a: (_ for _ in ()).throw(RuntimeError('refused here'))
    check('T5 a refused cell has no coadd_final', refuses(lambda: make(f'{TMP}/bad', '50MHz'), 'refused here')
          and os.listdir(f'{TMP}/bad/{LST}_50MHz') == [C.NEW])
    C.content_test = real

    # T8 Stokes I alone, V added later: the same bytes as all five at once
    two, md5 = f'{TMP}/two', lambda p: __import__('hashlib').md5(open(p, 'rb').read()).hexdigest()
    cells = (*cfg.SUBBAND_BANDS['Red'], 'Red')
    make(two, *cells, more=('--stokes', 'I'))
    names = [f'{v}_{s}.fits' for s in cells for v in C.I_IMAGES]
    where = lambda n, root, f: f"{root}/{LST}_{n.rsplit('_', 1)[1][:-5]}/{f}/{n}"
    sums = {n: md5(where(n, two, C.I_ONLY)) for n in names}
    check('T8 Stokes I alone: no coadd_final, no V, I images as in the full run',
          all(sorted(os.listdir(f'{two}/{LST}_{s}')) == [C.I_ONLY] and not [f for f in os.listdir(f'{two}/{LST}_{s}/{C.I_ONLY}') if f[0] == 'V'] for s in cells)
          and all(m == md5(where(n, dst, C.DONE)) for n, m in sums.items()))
    check('T8 not made twice', refuses(lambda: make(two, '32MHz', more=('--stokes', 'I')), 'overwrite') and refuses(lambda: make(two, '32MHz'), 'overwrite'))
    check('T8 V of a wideband before its members', refuses(lambda: make(two, 'Red', more=('--stokes', 'V')), 'members missing'))
    check('T8 V with another number table', refuses(lambda: make(two, '32MHz', numbers=numbers_table('o.csv', version='v-2'), more=('--stokes', 'V')), 'not one number'))
    f32 = where(f'{C.V_PARENT}_32MHz.fits', two, C.I_ONLY)
    shutil.copyfile(f32, f'{TMP}/keep')
    fits.setval(f32, 'MDWARP', value=True)
    check('T8 V of a cell dewarped since', refuses(lambda: make(two, '32MHz', more=('--stokes', 'V')), 'dewarp'))
    shutil.copyfile(f'{TMP}/keep', f32)
    f36 = where(f'{C.V_PARENT}_36MHz.fits', two, C.I_ONLY)
    shutil.copyfile(f36, f'{TMP}/keep')
    fits.setval(f36, 'MDWDATE', value='2026-12-29T00:00:00Z')
    check('T8 V of a cell whose dewarp was replaced', refuses(lambda: make(two, '36MHz', more=('--stokes', 'V')), 'dewarp of their own'))
    shutil.copyfile(f'{TMP}/keep', f36)
    make(two, *cells[:-1], more=('--stokes', 'V'))
    fred = where(f'{C.V_PARENT}_Red.fits', two, C.I_ONLY)
    shutil.copyfile(fred, f'{TMP}/keep')
    fits.setval(fred, 'MDWARP', value=True)
    check('T8 V of a wideband dewarped since', refuses(lambda: make(two, 'Red', more=('--stokes', 'V')), 'dewarp of their own'))
    shutil.copyfile(f'{TMP}/keep', fred)
    make(two, 'Red', more=('--stokes', 'V'))
    check('T8 V added: I files untouched, V = that of the full run', all(m == md5(where(n, two, C.DONE)) for n, m in sums.items())
          and all(sorted(os.listdir(f'{two}/{LST}_{s}')) == [C.DONE] and np.array_equal(pix(two, s, C.V_IMAGE)[1], pix(dst, s, C.V_IMAGE)[1], equal_nan=True)
                  and all(pix(two, s, C.V_IMAGE)[0][k] == pix(dst, s, C.V_IMAGE)[0][k] for k in (C.CARD, C.CARD_ERR, C.CARD_VER, 'THERMNOI', 'IMGRMS', 'FLUXVER')) for s in cells))
    check('T8 V a second time', refuses(lambda: make(two, '32MHz', more=('--stokes', 'V')), 'to add V to'))
    check('T8 THERMNOI', abs(pix(two, 'Red', C.V_PARENT)[0]['THERMNOI'] / (0.05 * pix(two, 'Red', C.V_PARENT)[0][C.CARD]) - 1) < 1e-5)

    # T9 a dewarp accepted for a cell of the new version: I resampled by the pipeline's own step, V gets the same field
    three, meas = f'{TMP}/three', f'{TMP}/meas'
    CDW = __import__('exopipe.phase3.lib.masters.coadd_dewarp', fromlist=['x'])
    make(three, *cfg.SUBBAND_BANDS['Red'], more=('--stokes', 'I'))
    n, cd = grid['Red']
    yy, xx = np.mgrid[:n, :n]
    os.makedirs(f'{meas}/{LST}/maps')
    edge = np.minimum(np.minimum(xx, yy), n - 1 - np.maximum(xx, yy)) > 2       # the frame cuts the horizon in this small image: no shift there
    fields = {sc: (0.8 * np.sin(xx / 40.0 + k) * edge, 0.6 * np.cos(yy / 30.0 + k) * edge) for k, sc in enumerate(('23MHz', 'Red', '27MHz', '32MHz'))}

    def save(sc, f, anchors=600):
        fits.HDUList([fits.PrimaryHDU()] + [fits.ImageHDU(d.astype(np.float32), name=m) for m, d in zip(('SCREEN_X', 'SCREEN_Y'), f)]).writeto(
            f'{meas}/{LST}/maps/{sc}_warp_screen.fits', overwrite=True)
        for e in (1, 2):
            fits.setval(f'{meas}/{LST}/maps/{sc}_warp_screen.fits', 'NANCHOR', value=anchors, ext=e)
    for sc, f in fields.items():
        save(sc, f)
    os.makedirs(f'{meas}/in')
    for sc in fields:       # the measurement reads a cell through a link of its own
        os.makedirs(f'{meas}/in/{LST}_{sc}')
        os.symlink(f'{three}/{LST}_{sc}/{C.I_ONLY}', f'{meas}/in/{LST}_{sc}/{C.DONE}')
    row = lambda sc, cv, root=f'{meas}/in': f'{LST},{sc},73MHz,OK,{root}/{LST}_{sc},1.2,0.9,600,30.0,{cv},8.0,22.0,2026-12-29T00:00:00Z'
    tab = table('mdw.csv', ['lst,scope,ref,status,input,med_before,med_after,n_anchors,anchor_off_med_as,cv_resid_med_as,warp_p50_as,warp_p95_as,measured_at',
                            row('23MHz', 20.0), row('Red', 21.0), row('27MHz', 27.0), row('32MHz', 20.0)])
    as32 = lambda f: tuple(np.asarray(x, np.float32).astype(float) for x in f)
    dewarp = lambda *sc: CDW.main([three, LST, *sc, '--table', tab, '--screens', meas, '--work', f'{TMP}/work'])
    beam = np.where(np.hypot(xx - n // 2, yy - n // 2) * np.radians(cd) < 1, np.sqrt(np.clip(1 - (np.hypot(xx - n // 2, yy - n // 2) * np.radians(cd)) ** 2, 0, 1)), np.nan)
    f23 = f'{three}/{LST}_23MHz/{C.I_ONLY}'
    for rob in ('R0', 'R075'):
        h = PB.pb_map_header(fits.getheader(f'{f23}/I_deep_Taper_{rob}_23MHz.fits'))
        for name, smear, m in ((PB.deep_pb_name('23MHz', rob), False, beam), (PB.peak_pb_name('23MHz', rob), True, 0.9 + 0.1 * beam)):
            h['PBSMEAR'] = smear
            fits.writeto(f'{f23}/{name}', m.astype(np.float32), h)
        for v in C.I_IMAGES:
            if v.endswith(rob):
                PB.apply_pbcorr(f'{f23}/{v}_23MHz.fits', beam, f'{f23}/{v}_pbcorr_23MHz.fits')
    os.rename(f'{f23}/{PB.peak_pb_name("23MHz", "R0")}', f'{TMP}/peak')
    I23 = {v: fits.getdata(f'{three}/{LST}_23MHz/{C.I_ONLY}/{v}_23MHz.fits') for v in C.I_IMAGES}
    check('T9 a beam map missing', refuses(lambda: dewarp('23MHz'), 'alone or with their beam maps') and C.I_ONLY in os.listdir(f'{three}/{LST}_23MHz'))
    shutil.rmtree(f'{TMP}/work/{LST}_23MHz_dewarp')
    shutil.move(f'{TMP}/peak', f'{f23}/{PB.peak_pb_name("23MHz", "R0")}')
    dewarp('23MHz')
    pb23 = np.squeeze(fits.getdata(f'{f23}/{PB.deep_pb_name("23MHz", "R075")}'))
    check('T9 beam maps with the field, corrected images made again', CDW.same(pb23, CDW.warp(beam, as32(fields['23MHz']))) and len(os.listdir(f23)) == 13
          and all(PB.sibling_check(f'{f23}/{v}_pbcorr_23MHz.fits', f'{f23}/{v}_23MHz.fits', pb23)[0] for v in C.I_IMAGES))
    now = {v: f'{three}/{LST}_23MHz/{C.I_ONLY}/{v}_23MHz.fits' for v in C.I_IMAGES}
    check('T9 I images resampled, number kept, field and images before kept',
          all(CDW.same(fits.getdata(p), CDW.warp(I23[v], as32(fields['23MHz']))) and not CDW.same(fits.getdata(p), I23[v]) and fits.getheader(p)['MDWARP'] is True
              and abs(fits.getheader(p)[C.CARD] - NUM['23MHz']) < 1e-9 for v, p in now.items())
          and np.array_equal(fits.getdata(f'{three}/before_dewarp/{LST}_23MHz/{C.V_PARENT}_23MHz.fits'), I23[C.V_PARENT], equal_nan=True)
          and os.path.exists(CDW.field_path(three, f'{LST}_23MHz')))
    check('T9 I images: the name says mdewarp', all(named(p) and '_shflux_mdewarp_dewarped_' in fits.getheader(p)['PRODNAME'] for p in now.values()))
    check('T9 not twice', refuses(lambda: dewarp('23MHz'), 'already got a dewarp'))
    check('T9 a cell the gates did not accept', refuses(lambda: dewarp('27MHz'), 'not accepted'))
    shutil.rmtree(f'{TMP}/work/{LST}_27MHz_dewarp')
    save('32MHz', fields['32MHz'], 599)
    check('T9 a field of another measurement', refuses(lambda: dewarp('32MHz'), 'anchors') and C.I_ONLY in os.listdir(f'{three}/{LST}_32MHz')
          and not fits.getheader(f'{three}/{LST}_32MHz/{C.I_ONLY}/{C.V_PARENT}_32MHz.fits').get('MDWARP'))
    shutil.rmtree(f'{TMP}/work/{LST}_32MHz_dewarp')
    save('32MHz', fields['32MHz'])
    other = table('mdw_other.csv', [open(tab).readline().strip(), row('32MHz', 20.0, SRC)])
    check('T9 a field measured on the installed co-add', refuses(lambda: CDW.main([three, LST, '32MHz', '--table', other, '--screens', meas, '--work', f'{TMP}/work']), 'was measured on')
          and not os.path.exists(f'{TMP}/work/{LST}_32MHz_dewarp'))
    MD = __import__('exopipe.phase3.lib.dewarp.master_dewarp', fromlist=['x'])
    saved_step = MD.apply_saved

    def damaged(change):            # one output file of the pipeline's step is wrong
        def step(lst, scope, *a):
            n_files = saved_step(lst, scope, *a)
            p = f"{os.environ['MDEWARP_OUT_ROOT']}/{lst}_{scope}/{MD.OUT_GEN}/{C.DONE}/{MD._out_name(C.V_PARENT + '_' + scope + '.fits', scope)}"
            with fits.open(p, mode='update', memmap=False) as f:
                change(f[0])
            return n_files
        return step

    def pixel(u):
        u.data[..., n // 2, n // 2] += 0.01 * np.nanmax(np.abs(u.data))

    for what, change, word in (('a pixel', pixel, 'not the resampled file'), ('the number card', lambda u: u.header.set(C.CARD, 1.0), 'number changed')):
        MD.apply_saved = damaged(change)
        check(f'T9 a resampled file with {what} changed', refuses(lambda: dewarp('32MHz'), word) and C.I_ONLY in os.listdir(f'{three}/{LST}_32MHz') and not os.path.exists(CDW.field_path(three, f'{LST}_32MHz')))
        MD.apply_saved = saved_step
        shutil.rmtree(f'{TMP}/work/{LST}_32MHz_dewarp')
        shutil.rmtree(f'{three}/{LST}_32MHz/{C.NEW}')
    make(three, 'Red', more=('--stokes', 'I'))
    red = pix2(three, 'Red', C.V_PARENT, C.I_ONLY)
    dewarp('Red')
    fp = CDW.field_path(three, f'{LST}_23MHz')
    shutil.copyfile(fp, f'{TMP}/keep')
    shutil.copyfile(f'{meas}/{LST}/maps/Red_warp_screen.fits', fp)
    check('T9 V with a field that is not that of the I images', refuses(lambda: make(three, '23MHz', more=('--stokes', 'V')), 'not the field'))
    shutil.copyfile(f'{TMP}/keep', fp)
    make(three, *cfg.SUBBAND_BANDS['Red'], 'Red', more=('--stokes', 'V'))
    h, v23 = pix(three, '23MHz', C.V_IMAGE)
    check('T9 V of a subband: the same field and cards', CDW.same(v23, CDW.warp(pix(dst, '23MHz', C.V_IMAGE)[1].astype(np.float32), as32(fields['23MHz'])))
          and named(f'{three}/{LST}_23MHz/{C.DONE}/{C.V_IMAGE}_23MHz.fits') and '_mdewarp_' in h['PRODNAME'] and h['MDWARP'] is True and h['MDWDATE'] == fits.getheader(f'{three}/{LST}_23MHz/{C.DONE}/{C.V_PARENT}_23MHz.fits')['MDWDATE'])
    real, table0 = PB.wideband_pb, PB.EMPIRICAL_TABLE
    PB.wideband_pb, PB.EMPIRICAL_TABLE = (lambda *a, **k: (0.9 * beam if k['stokes'] == 'V' else beam, {'residual_pb': 't', 'stokes': k['stokes'], 'chromatic': None})), 'x'
    PM = __import__('exopipe.phase3.lib.masters.pbcorr_masters', fromlist=['x'])
    before = {p: os.stat(f'{three}/{LST}_23MHz/{C.DONE}/{p}').st_mtime_ns for p in os.listdir(f'{three}/{LST}_23MHz/{C.DONE}')}
    got = PM.do_cell(three, f'{LST}_23MHz', variants=[C.V_IMAGE])
    PB.wideband_pb, PB.EMPIRICAL_TABLE = real, table0
    v23cf = f'{three}/{LST}_23MHz/{C.DONE}'
    vmap = np.squeeze(fits.getdata(f'{v23cf}/{PB.deep_pb_name("23MHz", "R0", "V")}'))
    check('T9 beam map of V with the field of the cell, Stokes I files untouched', got[0] == 1 and not got[2] and CDW.same(vmap, CDW.warp((0.9 * beam).astype(np.float32), as32(fields['23MHz'])))
          and not CDW.same(vmap, 0.9 * beam) and PB.sibling_check(f'{v23cf}/{C.V_IMAGE}_pbcorr_23MHz.fits', f'{v23cf}/{C.V_IMAGE}_23MHz.fits', vmap)[0]
          and all(os.stat(f'{v23cf}/{p}').st_mtime_ns == t for p, t in before.items()), str(got))
    w = np.array([weights[s] for s in cfg.SUBBAND_BANDS['Red']])
    want = CDW.warp(sum(k * pix(three, s, C.V_IMAGE)[1] for k, s in zip(w / w.sum(), cfg.SUBBAND_BANDS['Red'])).astype(np.float32), as32(fields['Red']))
    y, x = np.ogrid[:n, :n]
    inner = np.hypot(x - n // 2, y - n // 2) * np.radians(cd) < 0.85
    check('T9 V of a wideband: members, then its own field', np.nanmax(np.abs(pix(three, 'Red', C.V_IMAGE)[1] - want)[inner]) < 1e-5 * np.nanmax(np.abs(want))
          and not np.allclose(red[inner], pix(three, 'Red', C.V_PARENT)[1][inner]))

    # T10 the rim of a wideband at the horizon: 3 pixels may turn blank, not more
    rim, sine = f'{TMP}/rim', np.hypot(x - n // 2, y - n // 2) * np.radians(cd)
    os.makedirs(rim)
    for s in cfg.SUBBAND_BANDS['Red']:
        os.symlink(f'{dst}/{LST}_{s}', f'{rim}/{LST}_{s}')
    shutil.copytree(f'{dst}/{LST}_Red/{C.DONE}', f'{rim}/{LST}_Red/{C.NEW}')

    def blank_rim(width):
        for v in C.I_IMAGES:
            d, g = fits.getdata(f'{dst}/{LST}_Red/{C.DONE}/{v}_Red.fits', header=True)
            np.squeeze(d)[sine > 1 - width * np.radians(cd)] = np.nan
            fits.writeto(f'{rim}/{LST}_Red/{C.NEW}/{v}_Red.fits', d, g, overwrite=True)
        return lambda: C.content_test(SRC, rim, LST, 'Red', {(LST, k): (v, 0) for k, v in NUM.items()}, {}, 'I')
    check('T10 a blank rim of 3 pixels passes, of 6 pixels not', bool(blank_rim(2.9)()) and refuses(blank_rim(6), 'NaN pixels differ'))

    done = [f'{dst}/{LST}_{s}/{C.DONE}' for s in (*cfg.ALL_SUBBANDS, *C.BANDS)]
    check('T7 weights.csv copied, admissions.csv not', all(open(f'{d}/weights.csv').read() == open(f'{d.replace(dst, SRC)}/weights.csv').read()
                                                           and not os.path.exists(f'{d}/admissions.csv') for d in done))
    os.rename(f'{SRC}/{LST}_50MHz/{C.DONE}/weights.csv', f'{TMP}/w')
    check('T7 an installed cell without weights.csv', refuses(lambda: make(f'{TMP}/now', '50MHz'), 'weights.csv is missing') and not os.path.exists(f'{TMP}/now'))
    os.rename(f'{TMP}/w', f'{SRC}/{LST}_50MHz/{C.DONE}/weights.csv')

    h = pix(dst, '50MHz', C.V_PARENT)[0]
    check('T6 FLUXVER is not the installed one', not str(h['FLUXVER']).startswith(membership.REQUIRED_FLUXVER) and str(h['FLUXVER']).startswith(C.FLUX_VERSION))
    check('T6 pixel_factor', abs(FC.pixel_factor(h) / (0.99 * 1.03 * NUM['50MHz']) - 1) < 1e-5)
    print(f'{len(FAILED)} failed' + (f': {FAILED}' if FAILED else ''))
    shutil.rmtree(TMP)
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
