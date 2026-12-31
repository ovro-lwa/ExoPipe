#!/usr/bin/env python3
"""Tests of lib/hybrid/hour_scales.py (a reconstruction's large scales from hourly images): data-free, a few seconds.

    /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_hybrid_hour_scales.py

T1 the filter: all that the hybrid takes (below HYB_U_OUT wavelengths) passes unchanged, nothing beyond twice that; scale 1 = the hybrid's own G.
T2 the hybrid of (old + B (x) (hour - old)) takes the hour's large scales only.
T3 the agreement test sees a large-scale error that keeps the mean levels, and the refusal: worse than the old one, or below the limit.
T4 the cards: generation and nights of a subband and of a band stack with members of both generations; products of the old route unchanged.
T6 a source with another flux in the hourly image keeps the co-add's flux at large scales, and the sky around it still takes the hour's.
T8 the value taken for a source from the ring around it is the flux there, also where the model holds that flux in single pixels.
T7 a blob at a bright source in what the hybrid takes is refused; the same large scales all over the sky are not.
T9 the place of a strong source (Cassiopeia A) is kept also where its remains are fainter than SOURCE_JY; none is added twice or outside the co-add.
T5 a refused Taper residual stack stays a recorded refusal in the output run (18h 82 MHz Robust -0.75, 2026-12-31), for its own paths only.
"""
import json
import os
import sys
import tempfile

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from exopipe.phase3.lib.hybrid import hour_scales as HS                                    # noqa: E402
from exopipe.phase3.lib.hybrid import recon as REC                                         # noqa: E402
from exopipe.phase3.lib.hybrid.common import HOUR_GEN, hybrid_filter, lowpass              # noqa: E402

N, CD = 256, 0.4


def grid():
    y, x = np.indices((N, N)) - N / 2
    return x, y, np.hypot(x, y) * np.radians(CD)


def wave(wavelengths):
    """An east-west ripple of this many wavelengths (periods per radian), away from the image's edge."""
    x, _, r = grid()
    return np.cos(2 * np.pi * wavelengths * x * np.radians(CD)) * np.exp(-0.5 * (r / 0.25) ** 2)


def test_filter():
    u = np.hypot(np.fft.fftfreq(N)[:, None], np.fft.rfftfreq(N)[None, :]) / np.radians(CD)
    g, b = hybrid_filter(N, CD), hybrid_filter(N, CD, 2.0)
    assert (b[g > 0] == 1).all() and (b[u >= 120] == 0).all() and (b[u <= 60] == 1).all() and (g[u >= 60] == 0).all()


def test_takes_the_hours_large_scales():
    hour, old = 3 * wave(10) + wave(70) + 5 * wave(130), wave(10) + 2 * wave(130)
    new = old + lowpass(hour - old, CD, scale=2.0)
    c = slice(N // 4, 3 * N // 4)
    assert np.abs(lowpass(new, CD) - lowpass(hour, CD))[c, c].max() < 0.02
    assert np.abs(lowpass(old, CD) - lowpass(hour, CD))[c, c].max() > 1
    small = new - lowpass(new, CD, scale=2.0)
    assert np.abs(small - (old - lowpass(old, CD, scale=2.0)))[c, c].max() < 0.1


def test_sources_keep_the_flux_of_the_coadd():
    cd = 0.1                                                                     # degrees; 25.6 degrees across
    y, x = np.indices((N, N))
    r = np.hypot(x - N / 2, y - N / 2) * np.radians(cd)
    sky = np.cos(2 * np.pi * 5 * (x - N / 2) * np.radians(cd)) * np.exp(-0.5 * (r / 0.1) ** 2)       # a period of 11 degrees
    source = lambda y0, x0: 1.0 * ((y == y0) & (x == x0))
    old = 100 * source(120, 140) + sky
    hour = 160 * source(120, 140) + 90 * source(100, 90) + 3 * sky               # brighter; and one that the co-add's nights have subtracted
    found = HS.bright_sources([old, hour], r >= 0.2, cd)
    assert found == [(120, 140), (100, 90)]
    want = lowpass(2 * sky, cd, scale=2.0)
    error = lowpass(HS.without_sources(hour - old, found, cd), cd, scale=2.0) - want
    without = lowpass(hour - old, cd, scale=2.0) - want
    assert np.abs(error).max() < 0.3 and np.abs(without).max() > 6


def test_strong_places_are_kept_however_faint():
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    cd, h, (ra, dec) = 0.1, fits.Header(), HS.PR.STRONG[0]                       # Cassiopeia A; the field is centered 5 degrees from it
    for k, v in dict(NAXIS=2, NAXIS1=N, NAXIS2=N, CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=ra, CRVAL2=dec - 5, CRPIX1=N / 2 + 1, CRPIX2=N / 2 + 1, CDELT1=-cd, CDELT2=cd).items():
        h[k] = v
    x, y = (int(round(float(q))) for q in WCS(h).celestial.world_to_pixel(SkyCoord(ra, dec, unit='deg')))
    master = np.full((N, N), 0.1)
    master[y + 2, x - 1] = 0.5 * HS.SOURCE_JY                                    # its remains, 0.2 degrees off
    assert HS.bright_sources([master], np.zeros((N, N), bool), cd) == []
    assert HS.with_strong_places([], master, h, cd) == [(y + 2, x - 1)]           # the other strong sources are outside the field
    assert HS.with_strong_places([(y + 3, x - 1)], master, h, cd) == [(y + 3, x - 1)]
    assert HS.with_strong_places([], np.full((N, N), np.nan), h, cd) == []
    for c, there in ((dec - 78, True), (dec - 81, False)):                         # 12 and 9 degrees above the horizon
        g = h.copy(); g['CRVAL2'] = c; g['CDELT1'], g['CDELT2'] = -0.5, 0.5
        u, t = (int(round(float(q))) for q in WCS(g).celestial.world_to_pixel(SkyCoord(ra, dec, unit='deg')))
        low = np.full((N, N), 0.1); low[t, u] = 10.0
        assert ((t, u) in HS.with_strong_places([], low, g, 0.5)) == there, c
    old, hour = 10.0 * (np.hypot(*(np.indices((N, N)) - np.array([y + 2, x - 1])[:, None, None])) < 1), None
    hour = 3 * old + 1.0                                                          # brighter remains and a brighter sky in the hourly image
    new = lowpass(HS.without_sources(hour - old, HS.with_strong_places([], master, h, cd), cd), cd, scale=2.0)
    assert abs(new[y + 2, x - 1] - 1) < 0.05 < lowpass(hour - old, cd, scale=2.0)[y + 2, x - 1] - 1


def test_ring_level_of_a_model_in_single_pixels():
    from scipy.ndimage import gaussian_filter
    cd, level = 0.05, 0.33                                                       # degrees; Jy per pixel
    y, x = np.indices((N, N))
    a, few = np.hypot(x - N / 2, y - N / 2) * cd, (y % 3 == 0) & (x % 3 == 0)
    old = np.where(a < 1.5, 9 * level * few, level)                              # the same flux, one pixel in nine
    new = np.full((N, N), level)                                                 # nothing changes: no value at the source is right but 0
    at = lambda d, of: HS.without_sources(d, [(N // 2, N // 2)], cd, of)[N // 2, N // 2]
    assert abs(at(new - old, None) - level) < 1e-6                               # the fault of 2026-12-31: a plateau of `level`
    assert abs(at(new - old, gaussian_filter(new - old, 2.0))) < 0.02 * level


def test_blob_at_a_source_is_refused():
    cd = 0.1
    h = fits.Header()
    for k, v in dict(NAXIS=2, NAXIS1=N, NAXIS2=N, CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=100.0, CRVAL2=37.0, CRPIX1=N / 2 + 1, CRPIX2=N / 2 + 1, CDELT1=-cd, CDELT2=cd).items():
        h[k] = v
    y, x = np.indices((N, N))
    at = np.hypot(y - 120, x - 140) * cd
    r = np.hypot(x - N / 2, y - N / 2) * np.radians(cd)
    old, wide = np.zeros((N, N)), 0.5 * np.cos(2 * np.pi * 4 * (x - 140) * np.radians(cd))
    assert HS.test_blobs(old, wide, [(120, 140)], h, r, 1.0)['rows'][0]['blob_jy_taper_beam'] < 0.1
    try:
        HS.test_blobs(old, wide + 3 * np.exp(-0.5 * (at / 0.5) ** 2), [(120, 140)], h, r, 1.0)
    except HS.Refused as e:
        assert 'blob at a bright source' in str(e)
    else:
        raise AssertionError('not refused')


def test_agreement_and_refusal():
    x, y, r = grid()
    sky = (1 + np.cos(3 * x * np.radians(CD)) * np.cos(4 * y * np.radians(CD))) * (r < 1)
    wrong = sky + 1.2 * np.sin(6 * x * np.radians(CD)) * (r < 1)
    good, bad = HS.agreement(2 * sky + 0.1, sky, r, CD), HS.agreement(wrong, sky, r, CD)
    assert good['correlation'] > 0.99 and bad['correlation'] < 0.9 and good['left'] < bad['left']
    assert HS.sky_test('18h', '78MHz', 'R075', wrong, sky, sky, sky, r, CD)['verdict'] == 'pass'
    for old, new in ((sky, sky + 0.1 * (wrong - sky)), (wrong, wrong)):       # worse than the old one; below the limit
        try:
            HS.sky_test('18h', '78MHz', 'R075', old, new, sky, sky, r, CD)
        except HS.Refused:
            continue
        raise AssertionError('not refused')


def test_cards():
    hour = lambda *d: dict(generation=HOUR_GEN, hours=[dict(date=x, flux_number=dict(scale=0.9)) for x in d])
    old = dict(generation='lsrecon-v3-horizon-grad')
    h = fits.Header()
    REC.stamp_hours(h, {'78MHz': hour('2025-05-05')})
    assert (h['LSRGEN'], h['LSHOURS'], h['LSHSCL']) == (HOUR_GEN, '2025-05-05', '0.9000')
    h = fits.Header()
    REC.stamp_hours(h, {'46MHz': old, '50MHz': old, '55MHz': hour('2024-12-27', '2025-01-02'), '59MHz': hour('2024-12-27', '2025-01-02')})
    assert h['LSRGEN'] == 'lsrecon-v3-horizon-grad+' + HOUR_GEN and h['LSHOURS'] == '2024-12-27 2025-01-02: 55 59' and 'LSHSCL' not in h
    h = fits.Header()
    REC.stamp_hours(h, {'46MHz': old})
    assert not len(h)


def test_carries_the_refusal_of_a_residual_stack():
    from exopipe.phase3.lib.hybrid.master import stack_refused
    with tempfile.TemporaryDirectory() as d:
        old, new, c = f'{d}/old', f'{d}/new', '18h_82MHz'
        os.makedirs(f'{old}/_records/hybrid')
        os.makedirs(f'{old}/{c}')
        with open(f'{old}/_records/hybrid/stack.{c}_R075.json', 'w') as f:
            json.dump(dict(status='done', refused_items=[dict(path=f'{old}/{c}/T075_residual_stack.fits', reason='rebuild', gate='HG5')]), f)
        assert stack_refused(old, '18h', '82MHz', 'T075') == 'rebuild'
        HS.link(old, new, c)
        assert stack_refused(new, '18h', '82MHz', 'T075') == 'rebuild' and stack_refused(new, '18h', '82MHz', 'T0') is None


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
