#!/usr/bin/env python3
"""Tests of lib/hybrid/rescale.py (the hybrid route's inputs for the new co-add version): data-free, small images, a few seconds.

    /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_hybrid_rescale.py

T1 the stacks are the kept ones x the cell's number, the PSF stacks are links, inputs/ holds the new Masters, the records' limits scale.
T2 with a new dewarp the stacks are resampled with the field that the new Master was made with.
T3 refused, and nothing left under the cell's name: another number, a Master without the number's card, another field, other nights in the
   residual stack, a failed rebuild test, a cell that is there already.
T4 a residual stack that the kept run refused: its recorded refusal is written for master.stack_refused; without a recorded reason refused.
T6 the read-back test of the split beam correction (tests.pbcorr_split) divides by the smearing only where the beam map holds it: a corrected image
   made with a map of either kind passes, and fails when it was made for the other kind.
T7 cards: a corrected image, its beam-corrected version and its model get every card of their own co-add with its value, the noise of their own
   pixels and their own name; SSUB and the pixels stay; a second pass changes nothing.
T5 names: every image under its product name; an image without one is refused.
"""
import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np
from astropy.io import fits

for _name in ('bdsf', 'h5py'):         # not on GitHub's machines: the dewarp module imports them, the resampling tested here does not use them
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.phase3.lib.hybrid import rescale as R           # noqa: E402
from exopipe.phase3.lib.masters import coadd_dewarp as CD     # noqa: E402

CELL, BAND, N, NIGHTS = '08h_46MHz', '46MHz', 0.8125, ('2024-12-18', '2024-12-19')
TAPERS = {'R075': 'Taper_R075', 'R0': 'Taper_R0'}


def image(seed, n=96):
    a = np.random.default_rng(seed).normal(0, 1, (n, n)).astype(np.float32)
    a[n // 2, n // 3] = 50.0
    a[:3] = np.nan
    return a


def header(name=None, number=N, nights=NIGHTS):
    h = fits.Header()
    if name:
        h['PRODNAME'] = name
    if number:
        h['HRSCALE'], h['HRSCVER'] = number, 'v'
    for d in nights:
        h['HISTORY'] = f'COADD constituent {d}'
    return h


def make(field=None):
    """A kept run and a co-add cell of the new version: (co-add folder, kept run, output folder)."""
    d = tempfile.mkdtemp(prefix='rescale_')
    dst, old, out = f'{d}/new', f'{d}/kept', f'{d}/out'
    new = f'{dst}/{CELL}/coadd_stokes_i'
    for p in (new, f'{old}/{CELL}/inputs', out, f'{dst}/before_dewarp/{CELL}', f'{dst}/dewarp_fields'):
        os.makedirs(p)
    if field is not None:
        fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(field[0], name='SCREEN_X'), fits.ImageHDU(field[1], name='SCREEN_Y')]).writeto(CD.field_path(dst, CELL))
    for k, (v, t) in enumerate((('R075', 'T075'), ('R0', 'T0'))):
        m, name = image(k), f'I_deep_NoTaper_{v}_{BAND}.fits'
        fits.writeto(f'{old}/{CELL}/inputs/{name}', m)
        a = (m * np.float64(N)).astype(np.float32)
        if field is not None:
            fits.writeto(f'{dst}/before_dewarp/{CELL}/{name}', a, header())
            a = CD.warp(a, field)
        fits.writeto(f'{new}/{name}', a, header(f'master_{v}.fits'))
        fits.writeto(f'{new}/I_deep_{TAPERS[v]}_{BAND}.fits', image(9), header(f'taper_{v}.fits'))
        fits.writeto(f'{new}/{R.PBA.deep_pb_name(BAND, v)}', np.ones((96, 96), np.float32))
        for j, s in enumerate(('dirty_stack', 'dirty_halfA', 'dirty_halfB', 'psf_stack')):
            fits.writeto(f'{old}/{CELL}/{v}_{s}.fits', image(10 * k + j + 20))
        fits.writeto(f'{old}/{CELL}/{t}_residual_stack.fits', image(k + 50))
        with open(f'{old}/{CELL}/{v}_stack.json', 'w') as f:
            json.dump(dict(test_stack_rebuild=dict(verdict='pass', master_rms=2.0)), f)
        with open(f'{old}/{CELL}/{t}_stack.json', 'w') as f:
            json.dump(dict(test_stack_rebuild=dict(verdict='pass', master_rms=2.0), span_master=dict(nights=[dict(date=x) for x in NIGHTS])), f)
    R.kept_run = lambda band: old
    return dst, old, out


def refused(dst, out, word, what=None):
    try:
        (what or R.stacks)(dst, out, CELL)
    except R.Refused as e:
        assert word in str(e), e
        return True
    raise AssertionError(f'{word}: not refused')


def test_stacks_are_scaled():
    dst, old, out = make()
    R.stacks(dst, out, CELL)
    here = f'{out}/{CELL}'
    for s in ('R075_dirty_stack', 'R0_dirty_halfB', 'T075_residual_stack', 'T0_residual_stack'):
        np.testing.assert_allclose(fits.getdata(f'{here}/{s}.fits'), N * fits.getdata(f'{old}/{CELL}/{s}.fits'), rtol=1e-6)
    assert os.path.realpath(f'{here}/R0_psf_stack.fits') == os.path.realpath(f'{old}/{CELL}/R0_psf_stack.fits')
    np.testing.assert_array_equal(fits.getdata(f'{here}/inputs/I_deep_NoTaper_R075_{BAND}.fits'), fits.getdata(f'{dst}/{CELL}/coadd_stokes_i/I_deep_NoTaper_R075_{BAND}.fits'))
    with open(f'{here}/R075_stack.json') as f:
        rec = json.load(f)
    assert rec['test_stack_rebuild']['master_rms'] == 2.0 * N and rec['made_from']['number'] == N and not rec['made_from']['new_dewarp']
    assert refused(dst, out, 'exists')


def test_new_dewarp():
    y, x = np.mgrid[:96, :96]
    field = (0.7 + 0.01 * y, -0.4 + 0.005 * x)
    dst, old, out = make(field)
    R.stacks(dst, out, CELL)
    got, want = fits.getdata(f'{out}/{CELL}/R0_dirty_stack.fits'), CD.warp((fits.getdata(f'{old}/{CELL}/R0_dirty_stack.fits').astype(float) * N).astype(np.float32), field)
    np.testing.assert_array_equal(got, want)
    assert not np.allclose(np.nan_to_num(got), np.nan_to_num(N * fits.getdata(f'{old}/{CELL}/R0_dirty_stack.fits')))
    dst, old, out = make(field)
    os.remove(CD.field_path(dst, CELL))
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(field[0] + 0.3, name='SCREEN_X'), fits.ImageHDU(field[1], name='SCREEN_Y')]).writeto(CD.field_path(dst, CELL))
    assert refused(dst, out, 'the field is not the one') and not os.path.exists(f'{out}/{CELL}')


def test_refusals():
    p = f'{CELL}/coadd_stokes_i/I_deep_NoTaper_R075_{BAND}.fits'
    for change, word in ((lambda h: h.set('HRSCALE', 0.8126), 'is not 0.8126 x'), (lambda h: h.remove('HRSCALE'), 'has no HRSCALE')):
        dst, old, out = make()
        with fits.open(f'{dst}/{p}', mode='update', memmap=False) as f:
            change(f[0].header)
        assert refused(dst, out, word) and not os.path.exists(f'{out}/{CELL}')
    for name, change, word in (('T075', lambda r: r['span_master']['nights'].pop(), 'of other nights'), ('R0', lambda r: r['test_stack_rebuild'].update(verdict='FAILED'), 'rebuild test')):
        dst, old, out = make()
        q = f'{old}/{CELL}/{name}_stack.json'
        with open(q) as f:
            rec = json.load(f)
        change(rec)
        with open(q, 'w') as f:
            json.dump(rec, f)
        assert refused(dst, out, word) and not os.path.exists(f'{out}/{CELL}')


def test_refused_residual_stack():
    dst, old, out = make()
    os.remove(f'{old}/{CELL}/T075_stack.json')
    from exopipe.phase3.config import CFG
    keep = CFG.hybrid.WORK_ROOT
    try:
        setattr(CFG.hybrid, 'WORK_ROOT', f'{old}/none')
        assert refused(dst, out, 'no recorded refusal')
        shutil.rmtree(f'{out}/{CELL}.part')
        os.makedirs(f'{old}/none/Run_20261031_1')
        with open(f'{old}/none/Run_20261031_1/fleet_stack_x.csv', 'w') as f:
            f.write(f'{CELL}_T075,1,test_stack_rebuild FAILED: 0.2 of the peak\n')
        assert 'refused in the kept run' in R.stacks(dst, out, CELL)
    finally:
        setattr(CFG.hybrid, 'WORK_ROOT', keep)
    with open(f'{out}/_records/hybrid/stack.{CELL}_R075.json') as f:
        rec = json.load(f)
    assert rec['refused_items'][0]['path'] == f'{out}/{CELL}/T075_residual_stack.fits' and 'test_stack_rebuild FAILED' in rec['refused_items'][0]['reason']
    assert not os.path.exists(f'{out}/{CELL}/T075_residual_stack.fits') and os.path.exists(f'{out}/{CELL}/T0_residual_stack.fits')


def test_names():
    dst, old, out = make()
    R.names(dst, f'{out}/n', CELL)
    assert sorted(os.listdir(f'{out}/n/08h/{BAND}')) == sorted(['master_R075.fits', 'master_R0.fits', 'taper_R075.fits', 'taper_R0.fits', f'PB_deep_{BAND}.fits', f'PB_deep_R075_{BAND}.fits'])
    fits.writeto(f'{dst}/{CELL}/coadd_stokes_i/x.fits', image(3))
    assert refused(dst, f'{out}/n2', 'no product name', R.names)


def test_cards():
    dst, _old, out = make()
    new, d = f'{dst}/{CELL}/coadd_stokes_i', f'{out}/{CELL}'
    os.makedirs(d)
    stem = f'{BAND}_I_deep_Taper_Robust-0.75_shflux_%sdewarped_aligned_coadd_ssub-rst8_LST08h_20241218-20241219_N002'
    files = {stem % '' + '.fits': '', stem % 'pbcorr_' + '.fits': '_pbcorr', stem % '' + R.MODEL: ''}
    for p in ('', '_pbcorr'):
        h = header(f'taper{p}.fits')
        h['THERMNOI'], h['FLUXREF'], h['SSUB'], h['IMGRMS'], h['PBKIND'] = 0.04, ('2024-12-18', 'reference night'), False, 9.0, p or 'none'
        fits.writeto(f'{new}/I_deep_Taper_R075{p}_{BAND}.fits', image(9), h, overwrite=True)
    for k, f in enumerate(files):
        h = header('x.fits')
        h['THERMNOI'], h['SSUB'] = 0.05, True
        fits.writeto(f'{d}/{f}', image(30 + k), h)
    before = {f: fits.getdata(f'{d}/{f}') for f in files}
    assert 'THERMNOI' in R.cards(dst, out, CELL)
    for f, p in files.items():
        h, a = fits.getheader(f'{d}/{f}'), fits.getdata(f'{d}/{f}')
        assert (h['PRODNAME'], h['THERMNOI'], h['FLUXREF'], h['SSUB'], h['PBKIND']) == (f, 0.04, '2024-12-18', True, p or 'none'), (f, h['PRODNAME'])
        assert h.comments['FLUXREF'] == 'reference night' and 0.8 < h['IMGRMS'] < 1.2, h['IMGRMS']
        np.testing.assert_array_equal(a, before[f])
    assert R.cards(dst, out, CELL).endswith('nothing to change')


def test_hybrids():
    dst, _old, out = make()
    new, d = f'{dst}/{CELL}/coadd_stokes_i', f'{out}/{CELL}'
    os.makedirs(d)
    names = [f'I_deep_Taper_R075_lsrecon_lsfill_{BAND}.fits', f'I_deep_NoTaper_R075_lsrecon_pbcorr_{BAND}.fits']
    for t, p in (('Taper', ''), ('NoTaper', '_pbcorr')):
        h = header(f'{t}{p}.fits')
        h['THERMNOI'], h['FLUXREF'], h['P1RUN'], h['OTHER'] = 0.04, ('2024-12-18', 'reference night'), 'Run_a', 1
        fits.writeto(f'{new}/I_deep_{t}_R075{p}_{BAND}.fits', image(9), h, overwrite=True)
    sums = {}
    for k, f in enumerate(names):
        h = header(f)
        h['THERMNOI'], h['P1RUN'], h['IMGRMS'] = 0.05, 'Run_a', 7.0
        fits.writeto(f'{d}/{f}', image(30 + k), h)
        sums[f] = R.md5(f'{d}/{f}')
    os.symlink(f'{d}/{names[0]}', f'{d}/I_deep_Taper_R0_lsrecon_lsfill_{BAND}.fits')              # another run's file
    with open(f'{d}/R075_hybrid.json', 'w') as fh:
        json.dump(dict(products=[dict(path=f, md5=m) for f, m in sums.items()], other='x'), fh)
    before = {f: fits.getdata(f'{d}/{f}') for f in names}
    keep, n = R.CC._write, []

    def dies(*a, **k):                                                        # after one header, before the records
        if n:
            raise KeyboardInterrupt
        n.append(1)
        return keep(*a, **k)
    R.CC._write = dies
    try:
        R.hybrids(dst, out, CELL)
    except KeyboardInterrupt:
        pass
    finally:
        R.CC._write = keep
    assert n and os.path.exists(f'{d}/{R.MD5_NOTE}')
    assert R.hybrids(dst, out, CELL).count('FLUXREF') == 1
    assert not os.path.exists(f'{d}/{R.MD5_NOTE}')
    with open(f'{d}/R075_hybrid.json') as fh:
        rec = json.load(fh)
    for e in rec['products']:
        h = fits.getheader(f"{d}/{e['path']}")
        assert e['md5'] == R.md5(f"{d}/{e['path']}") != sums[e['path']] and rec['other'] == 'x'
        assert (h['THERMNOI'], h['FLUXREF'], h['IMGRMS']) == (0.04, '2024-12-18', 7.0) and 'OTHER' not in h
        np.testing.assert_array_equal(fits.getdata(f"{d}/{e['path']}"), before[e['path']])
    assert R.hybrids(dst, out, CELL).endswith('nothing to change')
    # a unit taken over from an older run: links become files, the records name them, the older run does not change
    run, f = f'{out}_older', f'I_deep_NoTaper_R0_lsrecon_{BAND}.fits'
    old = f'{run}/{CELL}'
    os.makedirs(old)
    h = header(f)
    h['THERMNOI'], h['P1RUN'] = 0.05, 'Run_a'
    fits.writeto(f'{old}/{f}', image(40), h)
    g = f'I_deep_NoTaper_R0_lsrecon_pbcorr_{BAND}.fits'
    h['PRODNAME'] = g
    fits.writeto(f'{old}/{g}', image(41), h)
    fits.writeto(f'{old}/R0_lsrecon_model.fits', image(42))
    shutil.copyfile(f'{new}/I_deep_NoTaper_R075_pbcorr_{BAND}.fits', f'{new}/I_deep_NoTaper_R0_pbcorr_{BAND}.fits')
    shutil.copyfile(f'{new}/I_deep_NoTaper_R075_pbcorr_{BAND}.fits', f'{new}/I_deep_NoTaper_R0_{BAND}.fits')
    was = R.md5(f'{old}/{f}')
    with open(f'{old}/R0_lsrecon.json', 'w') as fh:
        json.dump(dict(product=dict(path=f'{os.path.realpath(old)}/{f}', md5=was), product_pbcorr=dict(path=f'{os.path.realpath(old)}/{g}', md5=R.md5(f'{old}/{g}')), dirty=f'{os.path.realpath(old)}/R0_dirty_stack.fits'), fh)
    for x in (f, g, 'R0_lsrecon.json', 'R0_lsrecon_model.fits'):
        os.symlink(f'{old}/{x}', f'{d}/{x}')
    said = R.hybrids(dst, out, CELL)
    assert '3 links made files; 1 marked as taken over' in said and 'FLUXREF' in said, said
    with open(f'{d}/R0_lsrecon.json') as fh:
        rec = json.load(fh)
    assert not os.path.islink(f'{d}/{f}') and not os.path.islink(f'{d}/R0_lsrecon.json') and R.md5(f'{old}/{f}') == was
    assert rec['product'] == dict(path=f'{os.path.realpath(d)}/{f}', md5=R.md5(f'{d}/{f}')) and rec['dirty'].startswith(os.path.realpath(old))
    np.testing.assert_array_equal(fits.getdata(f'{d}/{f}'), fits.getdata(f'{old}/{f}'))
    assert rec['taken_over'] == dict(record=f'{os.path.realpath(old)}/R0_lsrecon.json', md5=R.md5(f'{old}/R0_lsrecon.json')) and os.path.islink(f'{d}/R0_lsrecon_model.fits')
    assert R.hybrids(dst, out, CELL).endswith('nothing to change')
    del rec['taken_over']                                                     # the mark is a statement about pixels: other pixels, no mark
    other = image(40)
    other[5, 5] *= 1.001
    fits.writeto(f'{d}/{f}', other, fits.getheader(f'{d}/{f}'), overwrite=True)
    with open(f'{d}/R0_lsrecon.json', 'w') as fh:
        json.dump(rec, fh)
    try:
        R.hybrids(dst, out, CELL)
    except R.Refused as e:
        assert 'not the pixels of' in str(e)
    else:
        raise AssertionError('marked as taken over with other pixels')
    fits.writeto(f'{d}/{f}', image(40), fits.getheader(f'{d}/{f}'), overwrite=True)
    os.makedirs(f'{out}_linked')                                              # the cell's folder is a link: the older run's files would change
    os.symlink(old, f'{out}_linked/{CELL}')
    try:
        R.hybrids(dst, f'{out}_linked', CELL)
    except R.Refused as e:
        assert 'no folder of this run' in str(e) and R.md5(f'{old}/{f}') == was
    else:
        raise AssertionError('an older run was changed through a link')
    with fits.open(f'{d}/{names[0]}', mode='update') as u:
        u[0].header['P1RUN'] = 'Run_b'
    try:
        R.hybrids(dst, out, CELL)
    except R.Refused:
        return
    raise AssertionError('another Phase 1 run than the co-add was not refused')


def test_split_correction_follows_the_map():
    from exopipe.phase3.lib.hybrid.tests import pbcorr_split
    d, n = tempfile.mkdtemp(prefix='rescale_'), 96
    f, y, x = float(R.PBA.cfg.SUBBAND_FREQ_HZ[BAND]['center']), *np.mgrid[:n, :n]
    h = fits.Header()
    for k, v in dict(CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=100.0, CRVAL2=37.2, CRPIX1=48.5, CRPIX2=48.5, CDELT1=-1.0, CDELT2=1.0, PBBMAJ=0.25).items():
        h[k] = v
    beam = np.exp(-((x - 47.5) ** 2 + (y - 47.5) ** 2) / 2 / 25 ** 2).astype(np.float32)
    A, C = np.random.default_rng(1).normal(0, 1, (2, n, n)).astype(np.float32)
    C = np.abs(C) * 20
    fits.writeto(f'{d}/A.fits', A)
    fits.writeto(f'{d}/C.fits', C)
    ph = h.copy()
    ph['PRODNAME'] = '46MHz_I_deep_NoTaper_Robust-0.75_shflux_pbcorr_dewarped_aligned_coadd_lsrecon_LST08h_20241218-20250111_N019.fits'
    ph['PBMETHOD'], ph['PBFLOOR'] = 'lsrecon-split', R.PBA.PB_FLOOR
    smear = R.PBA.chromatic_gain(h, (n, n), f, 0.25)[0].astype(np.float64)
    for kind in ('with', 'without'):
        m = h.copy()
        if kind == 'without':
            m['PBSMEAR'] = False
        fits.writeto(f'{d}/PB_{kind}.fits', beam, m)
        ch = smear if kind == 'with' else 1.0
        with np.errstate(invalid='ignore', divide='ignore'):
            P = np.where((beam > R.PBA.PB_FLOOR) & np.isfinite(ch), (A + C * (1 / ch - 1)) * ch / beam, np.nan)
        fits.writeto(f'{d}/P_{kind}.fits', P.astype(np.float32), ph)
    for made in ('with', 'without'):
        for kind in ('with', 'without'):
            ok, _err, why = pbcorr_split(f'{d}/P_{made}.fits', apparent=f'{d}/A.fits', compact=f'{d}/C.fits', pbs=[(f'{d}/PB_{kind}.fits', BAND, 1.0)])
            assert ok == (made == kind), (made, kind, why)


if __name__ == '__main__':
    fns = [(k, f) for k, f in sorted(globals().items()) if k.startswith('test_')]
    for k, f in fns:
        f()
        print('PASS', k)
    print(f'{len(fns)}/{len(fns)} PASS')
