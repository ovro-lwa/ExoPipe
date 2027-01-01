#!/usr/bin/env python3
"""The shortest baseline of an image in the headers of band stacks and co-adds (exopipe/common/baseline_limit.py).

  - a band stack of members with one limit says it, one of mixed members names those that have it, also the Full image from its
    three bands; no card where every member has every baseline; the number of baselines left out is never taken over;
  - a night's aligned image has the limit of its own image, never the template's; a co-add and its leave-one-out co-adds say what the
    nights have in common; nights that differ are refused before an output is written.
Through the functions that make these images in Phase 2 and Phase 3. Run: python -m pytest -q tests/test_baseline_limit.py"""
import os
import re
import sys

import numpy as np
import pytest
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exopipe.common import baseline_limit as BL          # noqa: E402

SEVEN = {'BLMIN': 7.0, 'BLMINN': 26}
SKY = {'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN', 'CRPIX1': 8., 'CRPIX2': 8., 'CDELT1': -.04, 'CDELT2': .04, 'CRVAL1': 10., 'CRVAL2': 40.,
       'BMAJ': .1, 'BMIN': .1, 'BPA': 0.}


def _cards(path):
    h = fits.getheader(str(path))
    return tuple(h.get(k) for k in ('BLMIN', 'BLMINSB', 'BLMINN'))


def _band(tmp_path, name, members):
    """The band stack of ``members`` ([(subband, has the limit)]) as Phase 2 makes it, the images at the subbands' true centers."""
    from exopipe.common import phase2_config as cfg
    from exopipe.phase2 import phase2_science_agg as SA
    paths = []
    for mhz, limit in members:
        paths.append(str(tmp_path / f'{name}_{mhz}.fits'))
        fits.writeto(paths[-1], np.ones((16, 16), 'f4'), fits.Header({**SKY, 'CRVAL3': cfg.SUBBAND_FREQ_HZ[f'{mhz}MHz']['center'] + 2e4 * (len(paths) - 2), **(SEVEN if limit else {})}))
    out = str(tmp_path / f'{name}.fits')
    assert SA._stack_images(paths, [1.] * len(paths), out, 'test')
    return out


GREEN = [(50, True), (41, False), (46, True), (59, True), (55, True)]
BLUE = [(64, True), (69, True), (73, True)]
RED = [(18, False), (23, False)]


@pytest.mark.parametrize('members, want', [(GREEN, (None, '7 m: 46 50 55 59', None)), (BLUE, (7.0, None, None)), (RED, (None, None, None)),
                                           (GREEN[1:2], (None, None, None))])
def test_a_band_stack_names_its_members(tmp_path, members, want):
    assert _cards(_band(tmp_path, 'x', members)) == want


def test_the_full_image_names_them_from_its_bands(tmp_path):
    from exopipe.phase2 import phase2_science_agg as SA
    for k, (some, want) in enumerate([((RED, GREEN, BLUE), '7 m: 46 50 55 59 Blue'), ((RED, RED, RED), None)]):
        os.makedirs(str(tmp_path / f'b{k}'))
        bands = {b: _band(tmp_path / f'b{k}', b, m) for b, m in zip(('Red', 'Green', 'Blue'), some)}
        assert SA._create_one_full_product((f'I/deep/{k}.fits', bands, dict.fromkeys(bands, 1.), dict.fromkeys(bands, 5), 50e6, 18e6, 85e6, 15,
                                            str(tmp_path / str(k)), ())) is not None
        full, = (tmp_path / str(k) / 'Full').rglob('*.fits')
        assert _cards(full) == (None, want, None)


def _nights(tmp_path, cards, template):
    from exopipe.phase3.lib.masters import coadd as CO
    head = fits.Header({'BUNIT': 'Jy/beam', **template})
    out = []
    for i, card in enumerate(cards):
        src, dest = str(tmp_path / f'n{i}-image.fits'), str(tmp_path / 'aligned' / f'2027-01-0{i + 1}_NoTaper_R0.fits')
        fits.writeto(src, np.full((8, 8), 1. + i, 'f4'), fits.Header({'BMAJ': .1, 'BMIN': .1, 'BPA': 0., **card}))
        assert CO.process_variant_image(src, None, np.ones((8, 8)), head, (8, 8), dest)
        assert _cards(dest) == (card.get('BLMIN'), card.get('BLMINSB'), None)          # its own, not the template's
        out.append((f'2027-01-0{i + 1}', dest, 1.))
    return CO, out, head


WIDE = {'BLMINSB': '7 m: 46 50 55 59'}


@pytest.mark.parametrize('template', [{}, SEVEN, WIDE])
@pytest.mark.parametrize('card, want', [(SEVEN, (7.0, None, None)), (WIDE, (None, WIDE['BLMINSB'], None)), ({}, (None, None, None))])
def test_a_co_add_says_what_its_nights_have_in_common(tmp_path, card, want, template):
    CO, nights, head = _nights(tmp_path, [card] * 3, template)
    out = str(tmp_path / 'coadd.fits')
    CO.coadd_inverse_variance([p for _, p, _ in nights], [1., 1., 1.], out, head, sigclip=False)
    assert _cards(out) == want and np.allclose(fits.getdata(out), 2.)
    assert CO.write_loo_masters(nights, out, str(tmp_path / 'loo'), 'I.fits') == 3
    assert {_cards(tmp_path / 'loo' / f) for f in os.listdir(str(tmp_path / 'loo'))} == {want}


@pytest.mark.parametrize('cards, named', [([SEVEN, {}, SEVEN], 'every baseline: 1, e.g. 2027-01-02_NoTaper_R0.fits'),
                                          ([SEVEN, dict(SEVEN, BLMIN=5.0), SEVEN], '5 m: 1, e.g. 2027-01-02_NoTaper_R0.fits'),
                                          ([WIDE, {'BLMINSB': '7 m: 50 55 59'}, WIDE], '7 m: 50 55 59: 1, e.g. 2027-01-02_NoTaper_R0.fits')])
def test_nights_that_differ_are_refused(tmp_path, cards, named):
    CO, nights, head = _nights(tmp_path, cards, {})
    out = str(tmp_path / 'coadd.fits')
    with pytest.raises(BL.LimitRefused, match=re.escape(named)):
        CO.coadd_inverse_variance([p for _, p, _ in nights], [1., 1., 1.], out, head, sigclip=False)
    assert not os.path.exists(out)


def test_a_missing_subband_is_named_as_a_possible_cause(tmp_path):
    CO, nights, head = _nights(tmp_path, [WIDE, {'BLMINSB': '7 m: 46 50 59'}, WIDE], {})
    with pytest.raises(BL.LimitRefused, match='or is missing from that image'):
        CO.coadd_inverse_variance([p for _, p, _ in nights], [1., 1., 1.], str(tmp_path / 'coadd.fits'), head, sigclip=False)


def test_a_regridded_image_keeps_it(tmp_path):
    from exopipe.phase3.lib.masters import coadd as CO
    wcs = {'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN', 'CRPIX1': 8., 'CRPIX2': 8., 'CDELT1': -.04, 'CDELT2': .04, 'CRVAL1': 10., 'CRVAL2': 40.}
    paths = [str(tmp_path / n) for n in ('n-image_dewarped.fits', 't-image_dewarped.fits')]
    for p, n, card in zip(paths, (20, 16), (dict(SEVEN, BLMINN=26), {'BLMIN': 5.0})):
        fits.writeto(p, np.ones((n, n), 'f4'), fits.Header({**wcs, 'BMAJ': .1, 'BMIN': .1, 'BPA': 0., **card}))
    head, _ = CO.build_template_header(paths[1])
    assert _cards(CO.regrid_image(paths[0], head, str(tmp_path / 'r.fits'))) == (7.0, None, None)


@pytest.mark.parametrize('sizes, want', [((10., 12., 8.), 8.), ((10., None, 8.), None), ((None, None, None), None)])
def test_the_size_measured_by_the_data_is_the_smallest_of_the_members(tmp_path, sizes, want):
    """MEASSCL (exopipe/common/measured_scale.py) through the band stack, the Full image, the aligned images and the co-add"""
    from exopipe.common import phase2_config as cfg
    from exopipe.phase2 import phase2_science_agg as SA

    def has(path):
        return fits.getheader(str(path)).get('MEASSCL')
    cards, paths = [{} if s is None else {'MEASSCL': s} for s in sizes], []
    for k, (mhz, card) in enumerate(zip((64, 69, 73), cards)):
        paths.append(str(tmp_path / f'{mhz}.fits'))
        fits.writeto(paths[-1], np.ones((16, 16), 'f4'), fits.Header({**SKY, 'CRVAL3': cfg.SUBBAND_FREQ_HZ[f'{mhz}MHz']['center'] + 2e4 * (k - 1), **card}))
    assert SA._stack_images(paths, [1.] * 3, str(tmp_path / 'band.fits'), 'test') and has(tmp_path / 'band.fits') == want
    bands = dict(zip(('Red', 'Green', 'Blue'), paths))
    assert SA._create_one_full_product(('I/deep/f.fits', bands, dict.fromkeys(bands, 1.), dict.fromkeys(bands, 5), 50e6, 18e6, 85e6, 15, str(tmp_path), ())) is not None
    assert has(next((tmp_path / 'Full').rglob('*.fits'))) == want
    CO, nights, head = _nights(tmp_path, cards, {'MEASSCL': 99.})
    assert [has(p) for _, p, _ in nights] == list(sizes)
    CO.coadd_inverse_variance([p for _, p, _ in nights], [1., 1., 1.], str(tmp_path / 'coadd.fits'), head, sigclip=False)
    assert has(tmp_path / 'coadd.fits') == want


def test_a_limit_written_as_text_is_the_number():
    assert BL.common({'a.fits': fits.Header({'BLMIN': '7.0'}), 'b.fits': fits.Header({'BLMIN': 7})}) == (7.0, None)


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))


def test_the_reconstructions_and_hybrids_say_it_too():
    """The band reconstruction and the Full hybrid from their subbands; subbands of before the cards leave the header as it is."""
    from exopipe.phase3.lib.hybrid import wideband as WB
    cubic = {'DWINTERP': 'cubic-spline'}
    h = fits.Header(SEVEN)                                                                      # a template's cards do not stay
    WB.member_cards(h, [('41MHz', fits.Header(cubic))] + [(f'{b}MHz', fits.Header(dict(SEVEN, **cubic))) for b in (46, 50, 55, 59)])
    assert (h.get('BLMIN'), h.get('BLMINSB'), h.get('BLMINN'), h.get('DWINTERP')) == (None, WIDE['BLMINSB'], None, 'cubic-spline')
    WB.member_cards(h, [(f'{b}MHz', fits.Header(SEVEN)) for b in (64, 69, 73, 78, 82)])
    assert (h.get('BLMIN'), h.get('BLMINSB'), h.get('DWINTERP')) == (7.0, None, None)
    old = fits.Header({'BMAJ': .1}); WB.member_cards(old, [('41MHz', fits.Header()), ('46MHz', fits.Header())])
    assert list(old) == ['BMAJ']


@pytest.mark.parametrize('night, master', [(SEVEN, {}), (SEVEN, SEVEN), ({}, {})], ids=['older co-add', 'new co-add', 'no limit'])
def test_a_night_is_subtracted_from_a_co_add_without_the_limit(tmp_path, monkeypatch, night, master):
    """A tapered night with the limit and a co-add from before it: subtracted as ever, and every product says the night's own limit"""
    from astropy.wcs import WCS
    from exopipe.phase3.lib.masters import coadd as CO
    n = 64
    sky = {**SKY, 'CRPIX1': 32., 'CRPIX2': 32., 'BUNIT': 'Jy/beam', 'CRVAL3': 47.84e6, 'RESTFRQ': 47.84e6, 'DATE-OBS': '2027-01-01T04:00:00', 'DURATION': 3580.}
    rng = np.random.default_rng(1)
    paths = {}
    for s in 'IV':
        paths[s] = str(tmp_path / f'night_{s}.fits')
        fits.writeto(paths[s], rng.normal(1, .1, (n, n)).astype('f4'), fits.Header({**sky, **night}))
    monkeypatch.setattr(CO, 'find_stokes_v_deep_image', lambda *a: paths['V'])
    monkeypatch.setattr(CO, 'HEADER_STANDARD', 'none')
    out, head, flat = tmp_path / 'subtracted', fits.Header({**sky, **master}), np.ones((n, n))
    out.mkdir()
    CO.subtract_night('2027-01-01', str(tmp_path), paths['I'], paths['I'], paths['V'], [1., 0., 0.], 20, 1., flat, flat, WCS(head).celestial, flat < 0, 2.5,
                      head, (n, n), str(out), '46MHz', '46MHz')
    made = sorted(os.listdir(str(out)))
    assert len(made) == 6 and {_cards(out / f)[:2] for f in made} == {(night.get('BLMIN'), None)}
    assert np.allclose(fits.getdata(str(out / '2027-01-01_I_sub_46MHz.fits')), fits.getdata(paths['I']) - 1, atol=1e-6)


def test_the_band_stacks_of_phase_1_name_their_members(tmp_path):
    from exopipe.common import phase2_config as cfg
    from exopipe.phase1 import post_process_science as PP
    for k, order in enumerate([GREEN, GREEN[::-1]]):                             # whichever image comes first
        paths = [str(tmp_path / f'{k}_{mhz}.fits') for mhz, _ in order]
        for p, (mhz, limit) in zip(paths, order):
            fits.writeto(p, np.ones((16, 16), 'f4'), fits.Header({**SKY, 'CRVAL3': cfg.SUBBAND_FREQ_HZ[f'{mhz}MHz']['center'], **(SEVEN if limit else {})}))
        assert PP._stack_images(paths, [1.] * len(paths), str(tmp_path / f'{k}.fits'), 'test', center_freq_hz=5e7)
        assert _cards(tmp_path / f'{k}.fits') == (None, '7 m: 46 50 55 59', None)
