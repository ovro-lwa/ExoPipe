#!/usr/bin/env python3
"""Tests of lib/hybrid/pairs.py (false compact sources of a reconstruction): data-free, some seconds.

    /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_hybrid_pairs.py

T1 a row of components of opposite sign that the PSF does not see is taken out, the source it runs through keeps its flux, a real source elsewhere
   and everything away from the row stay, and model (x) PSF + residual is unchanged.
T2 a real pair of unlike neighbors that the data hold (the co-add shows it) is left alone.
   In both the large scales that a hybrid takes stay the old reconstruction's, also at a source with negative remains.
T3 the test on the image: a compact peak of either sign that the co-add does not have is refused, a sidelobe at 3% of a bright source is not.
T5 a flux near a strong source or a region that is neither the co-add's nor the old reconstruction's is refused; one that agrees with either is not.
T4 the limit rises with the co-add's own values near a source and falls back to the noise away from it.
"""
import os
import sys

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.phase3.lib.hybrid import pairs as PR                                          # noqa: E402
from exopipe.phase3.lib.hybrid import recon as REC                                         # noqa: E402
from exopipe.phase3.lib.hybrid.common import HOUR_GEN, lowpass                             # noqa: E402

REC.bind()
N, CD, BEAM = 256, 0.1, 4.0                       # pixels, degrees, beam width in pixels


def header():
    h = fits.Header()
    for k, v in dict(NAXIS=2, NAXIS1=N, NAXIS2=N, CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=100.0, CRVAL2=37.0, CRPIX1=N / 2 + 1, CRPIX2=N / 2 + 1,
                     CDELT1=-CD, CDELT2=CD, CUNIT1='deg', CUNIT2='deg', BMAJ=BEAM * CD, BMIN=BEAM * CD, BPA=0.0).items():
        h[k] = v
    return h


def disk_psf(n=2 * N + 1, short=1.0):
    """The PSF of a uniform disk of baselines: nothing finer than its longest baseline, a period of 6.7 pixels; `short` = the weight of the
    baselines with periods above 12 pixels."""
    fy, fx = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n), indexing='ij')
    u = np.hypot(fy, fx)
    p = np.fft.fftshift(np.fft.ifft2(np.where(u < 1 / 12, short, 1.0) * (u < 0.6 / BEAM)).real)
    return p / p.max()


def comb():
    """Components of opposite sign along row 128 with a period of 5 pixels, as at LST 07h 18 MHz."""
    k, x = np.zeros((N, N)), np.arange(-32, 33)
    k[128, 128 + x] = 60 * np.cos(2 * np.pi * x / 5) * np.exp(-0.5 * (x / 10) ** 2)
    return k


def case(row=True, short=1.0):
    """(arrays, PSF, beam, co-add, header, image): a 40 Jy source at (128, 128), 10 Jy at (60, 60) and, along row 128, the comb."""
    h, P, rng = header(), disk_psf(short=short), np.random.RandomState(3)
    beam = REC.beam_image(h, (N, N))
    true = np.zeros((N, N))
    true[128, 128], true[60, 60] = 40, 10
    noise = REC.conv_kernel(rng.normal(0, 0.3, (N, N)), P)
    dirty = REC.conv_kernel(true, P) + noise
    K = true.copy()
    if row:
        K += comb()
    R = dirty - REC.conv_kernel(K, P)
    a = dict(model=K, final_residual=R, clean_residual=R.copy(), compact_restored=REC.conv_kernel(K, beam, N // 2, N // 2))
    return a, P, beam, REC.conv_kernel(true, beam, N // 2, N // 2) + noise, h, a['compact_restored'] + R


def test_row_is_taken_out():
    a, P, beam, master, h, image = case()
    # the premise: the Gaussian beam responds to the comb, the PSF does not
    assert np.abs(REC.conv_kernel(comb(), beam, N // 2, N // 2)).max() > 8 * np.abs(REC.conv_kernel(comb(), P)).max()
    b, change, regions = PR.corrected(a, P, beam, master, h)
    new = image + change
    assert len(regions) >= 1 and all(abs(g['y'] - 128) <= PR.BOX for g in regions)
    was, now = np.abs(image - master)[118:139, 90:167].max(), np.abs(new - master)[118:139, 90:167].max()
    assert was > 20 and now < 0.05 * was, (was, now)       # in this small image the row's period is 115 wavelengths, just inside the filter's end
    assert abs(new[128, 128] - master[128, 128]) < 1 and b['model'].min() > -0.5             # weak ends of the row, outside its region
    assert np.abs(b['model'] - a['model'])[:100].max() < 0.05 and np.abs(new - image)[40:80, 40:80].max() < 1.0
    total = lambda d: REC.conv_kernel(d['model'], P) + d['final_residual']
    assert np.abs(total(b) - total(a)).max() < 1e-6
    assert np.abs(REC.conv_kernel(b['model'], beam, N // 2, N // 2) + b['final_residual'] - new).max() < 1e-6


def test_large_scales_stay():
    """A partly subtracted source: the positive components that replace a row around it hold more flux than the old model, because the negative
    remains stay in the residual. The scales that the hybrid takes from a reconstruction do not get that excess."""
    a, P, beam, master, h, image = case(short=0.2)
    hole = -4.0 * (np.abs(np.hypot(*(np.indices((N, N)) - 128)) - 6) < 1)               # a ring of negative remains, CLEANed as such
    ring = REC.conv_kernel(hole, beam, N // 2, N // 2)
    a['model'], a['compact_restored'], image, master = a['model'] + hole, a['compact_restored'] + ring, image + ring, master + ring
    b, change, regions = PR.corrected(a, P, beam, master, h)
    wide = lambda d: np.abs(lowpass(d, abs(h['CDELT1']))).max()
    try:
        PR.lowpass = lambda d, cd, scale: np.zeros(d.shape)
        plain = PR.corrected(a, P, beam, master, h)[1]
    finally:
        PR.lowpass = lowpass
    assert regions and np.abs(change).max() > 20 and wide(plain) > 0.5
    assert max(wide(d) for d in (change, b['final_residual'] - a['final_residual'], b['clean_residual'] - a['clean_residual'])) < 0.01


def test_what_the_data_hold_stays():
    a, P, beam, master, h, image = case(row=False)
    a['model'][60, 63] = -3                       # an over-subtracted neighbor: opposite signs, but its response is within the data
    a['final_residual'] = a['final_residual'] + 3 * np.roll(P, (60 - N, 63 - N), (0, 1))[:N, :N]
    b, change, regions = PR.corrected(a, P, beam, master, h)
    assert regions == [] and (change == 0).all() and (b['model'] == a['model']).all()


def test_absent_peak_is_refused():
    _, _, beam, master, h, _ = case(row=False)
    s = PR.noise(master)
    assert PR.test_absent_peaks(master, master, h, 'same')['verdict'] == 'pass'
    lobe = master + 0.03 * 40 * np.roll(beam, (12, 12), (0, 1))
    assert PR.test_absent_peaks(lobe, master, h, 'sidelobe')['verdict'] == 'pass'
    at = PR.MAX_EXCESS * PR.EXCESS[0] * s                  # the limit away from every source, Jy/beam
    assert PR.test_absent_peaks(master + 0.8 * at * np.roll(beam, (-50, 30), (0, 1)), master, h, 'below the limit')['verdict'] == 'pass'
    for sign in (1, -1):
        bad = master + sign * 1.2 * at * np.roll(beam, (-50, 30), (0, 1))
        try:
            PR.test_absent_peaks(bad, master, h, 'false source')
        except REC.ReconRefusal as e:
            assert 'compact peak that the co-add does not have' in str(e)
        else:
            raise AssertionError('not refused')


def test_judge_applies_the_limits_to_a_measured_cell(tmp=None):
    import json
    import tempfile
    from exopipe.phase3.lib.hybrid import hour_scales as HS
    rows = lambda x: [dict(ra=1.0, dec=2.0, excess_jy_beam=3.0, coadd_peak_jy_beam=1.0, of_limit=x)]
    with tempfile.TemporaryDirectory() as run:
        def write(peak, blob, flux=0.0):
            os.makedirs(f'{run}/06h_78MHz', exist_ok=True)
            for v in ('R075', 'R0'):
                rec = dict(pairs=[], hours=[1], test_absent_peaks=dict(rows=rows(peak), noise_jy_beam=0.1, limits={}, max_of_limit=1e9, verdict='pass'),
                           test_blobs=dict(rows=[dict(blob_jy_taper_beam=blob)], limit=1e9, verdict='pass'),
                           test_source_flux=dict(rows=[dict(of_limit=flux)], limits={}, max_of_limit=1e9, verdict='pass'))
                assert PR.unjudged(rec)           # measured only: the wideband and hybrid stages refuse it
                with open(f'{run}/06h_78MHz/{v}_lsrecon.json', 'w') as f:
                    json.dump(rec, f)
        write(0.99 * PR.MAX_EXCESS, -0.99 * HS.MAX_BLOB, 0.99 * PR.MAX_FLUX)
        PR.judge(run, '06h_78MHz')
        with open(f'{run}/06h_78MHz/R0_lsrecon.json') as f:
            assert not PR.unjudged(json.load(f))
        nan = float('nan')
        for peak, blob, flux in ((1.01 * PR.MAX_EXCESS, 0, 0), (0, -1.01 * HS.MAX_BLOB, 0), (0, 0, 1.01 * PR.MAX_FLUX), (nan, 0, 0), (0, nan, 0), (0, 0, nan)):
            write(peak, blob, flux)
            try:
                PR.judge(run, '06h_78MHz')
            except RuntimeError:
                pass
            else:
                raise AssertionError((peak, blob, flux))
    assert not PR.unjudged(dict(generation='a record from before these tests'))


def test_source_flux():
    h, y, x = header(), *np.indices((N, N))
    h['CRVAL1'], h['CRVAL2'] = 299.868, 40.734    # Cygnus A in the middle, 25.6 deg across: no other strong source
    g = lambda j, i, width: np.exp(-0.5 * np.hypot(y - j, x - i) ** 2 / width ** 2)
    master = np.random.default_rng(1).normal(0, 0.2, (N, N)) + 50 * g(128, 128, BEAM / 2.3548) - 8 * g(135, 128, 4.0)
    regions = [dict(y=60, x=70)]
    of = lambda new, old: PR.source_fluxes(new, old, master, h, regions)
    broad = 20 * g(128, 128, 2.0)                 # what positive components alone leave: 25 Jy too much around a source of 50 Jy/beam
    t = of(master, master)
    assert t['n'] == 2 and {q['at'] for q in t['rows']} == {'region', 'strong source'} and PR.judged_flux(t, '')['verdict'] == 'pass'
    for new, old, ok in ((master, master + broad, True), (master + broad, master + broad, True), (master + broad, master, False), (master - broad, master, False),
                         (master + 5 * g(60, 70, 4.0), master, False)):
        t = of(new, old)
        try:
            PR.judged_flux(t, '')
        except RuntimeError:
            assert not ok, t['rows'][0]
        else:
            assert ok, t['rows'][0]


def test_filled_hybrid_keeps_the_strong_sources():
    import json
    import tempfile
    h, y, x = header(), *np.indices((N, N))
    h['CRVAL1'], h['CRVAL2'] = 299.868, 40.734
    g = lambda width: np.exp(-0.5 * np.hypot(y - 128, x - 128) ** 2 / width ** 2)
    master = (np.random.default_rng(1).normal(0, 0.2, (N, N)) + 50 * g(BEAM / 2.3548)).astype('f4')
    assert PR.filled_unjudged({}) and PR.filled_unjudged(dict(test_strong_sources=dict(verdict='pass', max_of_limit=2 * PR.MAX_FLUX)))
    h['LSRGEN'] = f'lsrecon-v3-horizon-grad+{HOUR_GEN}'
    with tempfile.TemporaryDirectory() as run:
        for name in ('18h_78MHz', '18h_Green'):   # a wideband has only the filled hybrid to judge
            os.makedirs(f'{run}/{name}')
            fits.writeto(f'{run}/{name}/taper.fits', master, h)
            for add, ok in ((0, True), (10 * g(40.0), True), (20 * g(2.0), False), (-20 * g(2.0), False)):     # large scales may change, the source may not
                fits.writeto(f'{run}/{name}/filled.fits', (master + add).astype('f4'), h, overwrite=True)
                for v in ('R075', 'R0'):
                    if name.endswith('MHz'):
                        good = dict(limits={}, max_of_limit=PR.MAX_FLUX, verdict='pass')
                        with open(f'{run}/{name}/{v}_lsrecon.json', 'w') as f:
                            json.dump(dict(pairs=[], test_absent_peaks=dict(good, rows=[dict(of_limit=0.1)], noise_jy_beam=0.1), test_source_flux=dict(good, rows=[])), f)
                    with open(f'{run}/{name}/{v}_hybrid.json', 'w') as f:
                        json.dump(dict(product=dict(path=f'{run}/{name}/filled.fits'), taper_master=f'{run}/{name}/taper.fits'), f)
                try:
                    PR.judge(run, name)
                except RuntimeError:
                    assert not ok, (name, ok)
                else:
                    assert ok, (name, ok)
                with open(f'{run}/{name}/R075_hybrid.json') as f:
                    assert PR.filled_unjudged(json.load(f)) != ok
        h['LSRGEN'] = 'lsrecon-v3-horizon-grad'   # the standing hybrid of an hour without an hourly image: recorded, not refused
        fits.writeto(f'{run}/18h_Green/filled.fits', (master + 20 * g(2.0)).astype('f4'), h, overwrite=True)
        PR.judge(run, '18h_Green')
        with open(f'{run}/18h_Green/R0_hybrid.json') as f:
            rec = json.load(f)
        assert rec['test_strong_sources']['verdict'] == 'caveat' and rec['test_strong_sources']['rows'][0]['of_limit'] > 1 and not PR.filled_unjudged(rec)
        with open(f'{run}/18h_78MHz/R0_lsrecon.json', 'w') as f:
            json.dump({}, f)                      # a reconstruction taken over unchanged: only its filled hybrid is judged
        fits.writeto(f'{run}/18h_78MHz/filled.fits', master, h, overwrite=True)
        assert "R0: the old run's" in PR.judge(run, '18h_78MHz')
        with open(f'{run}/18h_78MHz/R0_hybrid.json') as f:
            assert not PR.filled_unjudged(json.load(f))
        os.remove(f'{run}/18h_78MHz/R0_lsrecon.json')
        try:
            PR.judge(run, '18h_78MHz')            # a subband without its record is not passed over
        except OSError:
            pass
        else:
            raise AssertionError('passed without a record')


def test_limit():
    _, _, _, master, h, _ = case(row=False)
    lim, s = PR.allowed(master, h, PR.EXCESS), PR.noise(master)
    assert abs(lim[128, 128] - max(60 * s, master[128, 128])) < 1e-9
    assert abs(lim[200, 30] - max(60 * s, np.abs(master[160:241, :71]).max() * 0.05)) < 1e-9
    assert (lim >= 60 * s).all()


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_') and callable(f):
            f()
            print('ok', name)
    print('all passed')
