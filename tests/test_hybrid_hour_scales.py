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
T10 a synthetic cell from its files to its files: the new image has the hour's large scales at the co-add's flux scale, in the model's part and in the
   residual's, and the co-add's flux at a strong source; each fault of an input (a night outside the co-add or excluded, another date, frequency
   or grid, a blank image, a flux number out of its limits, an old image changed since its record) refuses, and nothing is left on disk.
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


class Cell:
    """The files of a cell 18h 78 MHz in a temporary folder, 25.6 degrees across: co-add, old run and one hourly image. Cassiopeia A, 15 Jy, is the field's
    center; sources of 40 and 45 Jy; the hourly image is the sky / FLUX, half of its large scales in its residual, with twice the flux at Cassiopeia A and the last."""
    CD, LST, BAND, DATE, FLUX = 0.1, '18h', '78MHz', '2025-05-05', 0.8
    AT, CAS, OTHER = (90, 150), (128, 128), (170, 100)

    def __init__(self, d):
        REC.bind()
        self.old, self.images, self.out = f'{d}/old', f'{d}/images', f'{d}/out'
        self.hour = f'{self.images}/{self.LST}_{self.DATE}_78'
        src = f'{self.old}/{self.LST}_{self.BAND}'
        for q in (f'{src}/inputs', self.hour, self.out):
            os.makedirs(q)
        h = fits.Header()
        for k, v in dict(NAXIS=2, NAXIS1=N, NAXIS2=N, CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=HS.PR.STRONG[0][0], CRVAL2=HS.PR.STRONG[0][1], CRPIX1=N / 2 + 1,
                         CRPIX2=N / 2 + 1, CDELT1=-self.CD, CDELT2=self.CD, BMAJ=0.4, BMIN=0.4, BPA=0.0, CRVAL3=80.0e6).items():
            h[k] = v
        self.h, y, x = h, *np.indices((N, N))
        self.beam = REC.beam_image(h, (N, N))
        self.conv = lambda m: REC.conv_kernel(m, self.beam, N // 2, N // 2)
        wide = lambda period: 1 + 0.5 * np.cos(2 * np.pi * (x - 128) * self.CD / period) * np.cos(2 * np.pi * (y - 128) * self.CD / period)
        self.wide = 0.1 * wide(9.0)                                                  # Jy per pixel: 1.8 Jy/beam
        points = lambda cas, other=45.0: 40.0 * ((y == self.AT[0]) & (x == self.AT[1])) + other * ((y == self.OTHER[0]) & (x == self.OTHER[1])) + cas * ((y == self.CAS[0]) & (x == self.CAS[1]))
        noise = 0.05 * np.random.default_rng(4).normal(size=(N, N))
        self.model_old = points(15.0) + self.wide + 0.1 * np.sin(2 * np.pi * (x - 128) * self.CD / 7.0)             # the old large scales are wrong
        self.master = (self.conv(points(15.0)) + noise).astype('f4')
        self.prior = self.wide
        P = np.zeros((2 * N + 1, 2 * N + 1)); P[N - N // 2:N + N // 2, N - N // 2:N + N // 2] = self.beam
        self.write(f'{d}/psf2x.fits', P); self.write(f'{d}/taper.fits', self.master)
        self.taper, new = f'{d}/taper.fits', self.conv(self.model_old) + noise
        new[:12] = np.nan                                                            # blank, as below the horizon
        for v in ('R075', 'R0'):
            self.write(f'{src}/inputs/I_deep_NoTaper_{v}_{self.BAND}.fits', self.master)
            self.write(f'{src}/{v}_psf_stack.fits', self.beam)
            self.write(f'{src}/I_deep_NoTaper_{v}_lsrecon_{self.BAND}.fits', new)
            for k, a in dict(model=self.model_old, final_residual=noise, clean_residual=noise, compact_restored=self.conv(points(15.0))).items():
                self.write(f'{src}/{v}_lsrecon_{k}.fits', a)
            self.dump(f'{src}/{v}_stack.json', dict(nights=[dict(date=self.DATE)], span={}))
            self.dump(f'{src}/{v}_lsrecon.json', dict(generation='lsrecon-v3-horizon-grad', prior_fit={}, psf2x=f'{d}/psf2x.fits', psf2x_md5=HS.md5(f'{d}/psf2x.fits'),
                      product=dict(path=f'{src}/I_deep_NoTaper_{v}_lsrecon_{self.BAND}.fits', md5=HS.md5(f'{src}/I_deep_NoTaper_{v}_lsrecon_{self.BAND}.fits'))))
            self.pieces = dict(model=(points(30.0, 90.0) + 0.5 * self.wide) / self.FLUX, residual=self.conv(0.5 * self.wide) / self.FLUX + noise)
            self.pieces['image'] = self.conv(self.pieces['model']) + self.pieces['residual']
            for k, a in self.pieces.items():
                self.write(self.path(v, k), a, **{'DATE-OBS': f'{self.DATE}T10:59:00'})
        self.dump(f'{self.hour}/hour.json', dict(start='', end='', sun_elevation_deg=0, ms='', prior_fit=dict(scale=1 / self.FLUX, constant_K=0.0)))

    def path(self, v, k):
        return f"{self.hour}/78-I-Deep-{HS.VARIANT[v][1]}-{k}.fits"

    def write(self, path, a, **cards):
        h = self.h.copy()
        for k, v in cards.items():
            h[k] = v
        fits.writeto(path, np.asarray(a, 'f4'), h, overwrite=True)

    def dump(self, path, rec):
        with open(path, 'w') as f:
            json.dump(rec, f)

    def flux(self, a, at):
        return HS.PR.box_flux(np.asarray(a, float), *at, self.CD, self.beam.sum())

    def run(self, excluded=()):
        """hour_scales.cell on these files. Not here: the sky maps, the catalog of the compact sources, the grammar of the product names, data_decisions.csv."""
        from unittest import mock
        from exopipe.phase3.core import exclusions
        ratio = lambda a, b, *_: dict(n=200, median=self.flux(a, self.AT) / self.flux(b, self.AT), p16=0, p84=0, tolerance=0.1)

        class Tier:
            excluded_constituents = staticmethod(lambda lst, scope, dates: [d for d in dates if (lst, scope, d) in excluded])

        def prior(band, ind, freq_mhz=None, sky_map=None):
            everywhere = np.ones((N, N), bool)
            return self.prior * (sky_map != 'one'), everywhere.copy(), everywhere.copy(), {}

        def product(a, name, wd):
            self.write(f'{wd}/{name}', a)
            return dict(path=f'{wd}/{name}', md5=HS.md5(f'{wd}/{name}'), prodname=name)

        stand = dict(diffuse_prior=prior, compact_ratio=ratio, installed_master=lambda *a: (self.taper, self.taper),
                     write_master=lambda new, mh, lst, band, v, wd, *a: product(new, f'I_deep_NoTaper_{v}_lsrecon_{band}.fits', wd),
                     write_pbcorr_split=lambda prod, C, band, v, ind, wd, span: product(C, f'I_deep_NoTaper_{v}_lsrecon_pbcorr_{band}.fits', wd))
        with mock.patch.multiple(REC, **stand), mock.patch.object(exclusions, 'for_tier', lambda tier: Tier), \
                mock.patch.object(HS.CFP, '_constituent_dates', lambda h: [self.DATE]):
            return HS.cell(self.old, self.images, self.out, f'{self.LST}_{self.BAND}')


def test_flux_number_limits():
    from unittest import mock
    REC.bind()
    lo, hi = HS.FLUX_LIMITS
    for n, m, ok in ((200, 1.0, True), (REC.COMPACT_N_MIN, 1.0, True), (REC.COMPACT_N_MIN - 1, 1.0, False), (200, 0.99 * lo, False), (200, 1.01 * hi, False),
                     (200, float('nan'), False)):
        with mock.patch.object(REC, 'compact_ratio', lambda *a: dict(n=n, median=m, p16=m, p84=m)):
            try:
                assert HS.flux_number(None, None, None, 'l', 'b')['scale'] == m and ok, (n, m)
            except HS.Refused:
                assert not ok, (n, m)


def test_a_cell_from_files_to_files():
    from exopipe.phase3.config import CFG
    from exopipe.phase3.steps import hybrid as ST
    with tempfile.TemporaryDirectory() as d:
        c = Cell(d)
        c.run()
        here = f'{c.out}/{c.LST}_{c.BAND}'
        inner = slice(48, 208)
        for v in ('R075', 'R0'):
            new, model, resid = (HS.rd(f'{here}/{q}.fits') for q in (f'I_deep_NoTaper_{v}_lsrecon_{c.BAND}', f'{v}_lsrecon_model', f'{v}_lsrecon_final_residual'))
            assert np.isnan(new[:12]).all() and np.isfinite(new[12:]).all() and np.nanmax(np.abs(c.conv(model) + resid - new)) < 1e-3
            wide = lambda a: lowpass(a - c.master, c.CD)[inner, inner]                # the co-add holds the sources and no large scales
            true = wide(c.conv(c.wide) + c.master)
            assert np.abs(wide(c.conv(c.model_old)) - true).max() > 1 and np.abs(wide(new) - true).max() < 0.25, v
            half = lowpass(c.conv(0.5 * c.wide), c.CD)[inner, inner]                   # of each part, half: the flux number is in both
            assert np.abs(lowpass(resid, c.CD)[inner, inner] - half).max() < 0.1
            for at in (c.AT, c.CAS, c.OTHER):
                assert abs(c.flux(new, at) - c.flux(c.master, at)) < 0.6, (v, at, c.flux(new, at))
            with open(f'{here}/{v}_lsrecon.json') as f:
                rec = json.load(f)
            assert rec['generation'] == HOUR_GEN and abs(rec['hours'][0]['flux_number']['scale'] - c.FLUX) < 0.01 and not HS.PR.unjudged(rec)
            why = ST._sky_map_problem(c.out, c.LST, [c.BAND], v)                       # no word on the tests; this record names no sky map
            assert 'another sky map' in why and 'not judged' not in why
            rec['prior'] = dict(sky_map=REC.SKY_MAP)
            c.dump(f'{here}/{v}_lsrecon.json', rec)
            assert ST._sky_map_problem(c.out, c.LST, [c.BAND], v) is None
            for spoil in (lambda q: q['test_source_flux'].update(max_of_limit=9), lambda q: q.pop('test_absent_peaks'), lambda q: q['test_blobs'].update(verdict='fail')):
                bad = json.loads(json.dumps(rec)); spoil(bad)
                c.dump(f'{here}/{v}_lsrecon.json', bad)
                assert 'not judged by this code' in ST._sky_map_problem(c.out, c.LST, [c.BAND], v)


def test_a_cell_with_a_faulty_input_is_refused():
    def shifted(c):
        for v in ('R075', 'R0'):
            c.write(c.path(v, 'image'), c.pieces['image'], CRPIX1=N / 2 + 2, **{'DATE-OBS': f'{c.DATE}T10:59:00'})

    def rewrite(k, a=None, **cards):
        return lambda c: c.write(c.path('R075', k), c.pieces[k] if a is None else a, **dict({'DATE-OBS': f'{c.DATE}T10:59:00'}, **cards))

    def brighter(c):
        for v in ('R075', 'R0'):
            for k in c.pieces:
                c.write(c.path(v, k), 3 * c.pieces[k], **{'DATE-OBS': f'{c.DATE}T10:59:00'})

    def another_night(c):
        os.rename(c.hour, c.hour.replace(c.DATE, '2025-05-09'))

    def old_changed(c):
        c.write(f'{c.old}/{c.LST}_{c.BAND}/I_deep_NoTaper_R075_lsrecon_{c.BAND}.fits', c.master)

    def psf_changed(c):
        c.write(f'{c.old}/../psf2x.fits', np.zeros((2 * N + 1, 2 * N + 1)))

    nothing = lambda c: None
    cases = [('is excluded for 18h 78MHz', nothing, [('18h', '78MHz', '2025-05-05')]), ('is not a night of the co-add', another_night, ()),
             ('not on the grid', shifted, ()), ('changed since its record', old_changed, ()), ('changed since its record', psf_changed, ()), ('flux number', brighter, ()),
             ('wanted 2025-05-05', rewrite('residual', **{'DATE-OBS': '2025-05-09T10:59:00'}), ()), ('MHz, wanted', rewrite('model', CRVAL3=75.41e6), ()),
             ('or blank', rewrite('residual', np.full((N, N), np.nan)), ()), ('no hourly image', lambda c: os.rename(c.hour, f'{c.images}/18h_{c.DATE}_73'), ())]
    for word, fault, excluded in cases:
        with tempfile.TemporaryDirectory() as d:
            c = Cell(d)
            fault(c)
            try:
                c.run(excluded)
            except HS.Refused as e:
                assert word in str(e), (word, str(e)[:300])
            else:
                raise AssertionError(f'not refused: {word}')
            assert os.listdir(c.out) == [], word


if __name__ == '__main__':
    for name, f in sorted(globals().items()):
        if name.startswith('test_'):
            f()
            print('ok', name)
