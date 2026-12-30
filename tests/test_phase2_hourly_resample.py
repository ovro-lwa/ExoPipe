#!/usr/bin/env python3
"""STANDING TEST - Phase 2 makes the one-hour images with a cubic spline after the cascade, and nothing else changes (Gregg
2026-12-27, "And 1-3 are approved!", decision 3 of the deep imaging document: cubic instead of linear in the hourly dewarp).
Synthetic work directory; the linear images and the shift-field file are made by the cascade's own functions. Asserts:
  (i)    resample = scipy map_coordinates order 3 of the image with its blanks set to zero, NaN exactly where the linear image
         has NaN; a zero shift returns the image; it equals the multi-night dewarp's (lib/dewarp/master_dewarp.resample);
  (ii)   the peak of a compact source shifted by half a pixel is kept within 2% where linear interpolation loses more than 5%,
         and the total flux of both is the same within 0.5%;
  (iii)  resample_hour makes every deep/ image again, I and V, plain and beam-corrected, from the saved shift field, with the
         card DWINTERP and every other card kept; undewarped images, 10-minute images and the shift field keep their bytes;
  (iv)   a subband without a shift field (optical flow) keeps its bytes;
  (v)    refuses: a shift field that is not the image's, a missing undewarped image, a second pass over its own images;
  (vi)   remove_resampled removes its own images only;
  (vii)  phase2_controller runs it after the cascade and 13 MHz and before anything reads the dewarped images;
  (viii) the hour image that a 10-minute image is compared with: as it is when both were resampled in the same way, else the
         cascade's linear image of the subband, made again in memory; a source of known flux then leaves less than 1.5% of
         its peak (3% and more without this), for a subband and for 13 MHz, in the function, in the Stokes I search and in
         the photometry; a beam-corrected image is made again from the undewarped beam-corrected one (the primary beam of
         the test is neither 1 nor flat); the files keep their bytes;
  (ix)   a band stack of two kinds, a stack with members of two kinds and a subband without its shift field are refused, the
         photometry of the band's 10-minute images is then left out with one error line; a stack carries its members' card;
  (x)    a multi-night co-add names in its header how the one-hour images of its nights were resampled, whatever its template
         says; nights resampled in different ways, and a band image with members of two kinds, are refused by name before
         anything is written; a night that was not dewarped goes with either kind; its leave-one-out co-adds say the same."""
import hashlib
import logging
import os
import re
import sys
import types

import numpy as np
import pytest

REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
sys.path.insert(0, REPO)
import exopipe  # noqa: E402,F401
from astropy.io import fits  # noqa: E402
from astropy.wcs import WCS  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

for _name in ('bdsf', 'h5py'):                    # not in the data-free runner's image; nothing here uses them
    try:
        __import__(_name)
    except ImportError:
        sys.modules[_name] = types.ModuleType(_name)
from exopipe.phase2 import cascade_dewarp as CD  # noqa: E402
from exopipe.phase2 import hourly_resample as HR  # noqa: E402

LOG = logging.getLogger('test')
N = 96
GY, GX = np.mgrid[:N, :N]


def _sky(seed=1, fwhm=2.7, x=48.0, y=47.0):
    im = 10 * np.exp(-4 * np.log(2) * ((GX - x) ** 2 + (GY - y) ** 2) / fwhm ** 2)
    im = (im + np.random.default_rng(seed).normal(0, .01, (N, N))).astype(np.float32)
    im[:6], im[:, :6] = np.nan, np.nan
    return im


def _screens(a=.3):
    return .5 + a * np.sin(GX / 40), -.5 + a * np.cos(GY / 40)


def _beam(n, x0, y0):
    """A primary beam that is not 1 and not flat: 0.25 to 0.75, 0.46 at (x0, y0), falling along both axes."""
    y, x = np.mgrid[:n, :n]
    return (.46 - .29 * np.tanh((x - x0) / 25.) - .1 * np.sin((y - y0) / 20.)).clip(.25, .75).astype(np.float32)


def _md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def _hour(tmp_path, bands=('73MHz', '82MHz'), field=True, folders=('I/deep', 'V/deep', 'I/diffuse', 'I/10min', 'V/10min')):
    """A work directory as the cascade leaves it. Returns (its path, {dewarped image: undewarped array})."""
    w, made = str(tmp_path / '07h' / '2025-01-10' / 'Science_1'), {}
    for k, b in enumerate(bands):
        sx, sy = _screens(.3 + .1 * k)
        for folder in folders:
            d = os.path.join(w, b, folder)
            os.makedirs(d)
            for i, name in enumerate(('T-image', 'T-image.pbcorr')):
                im = _sky(10 * k)
                if not i:                              # the image as the array saw it; .pbcorr is divided by the beam
                    im = im * _beam(N, 48., 47.)
                h = fits.Header()
                h['BMAJ'], h['OBJECT'] = .1, f'{b}{folder[0]}{name}'
                p = os.path.join(d, name + '.fits')
                fits.writeto(p, im, h)
                fits.writeto(p.replace('.fits', '_dewarped.fits'), CD.apply_warp(im, sx, sy), h)
                if '10min' not in folder:
                    made[p.replace('.fits', '_dewarped.fits')] = (im, sx, sy)
        if field:
            CD._save_warp_screen(sx, sy, WCS(naxis=2), b, os.path.join(w, 'Dewarp_Diagnostics'), 'rbf', 'mq', 9, LOG, work_dir=w)
    return w, made


def _others(w, made):
    return {p: _md5(p) for d, _, f in os.walk(w) for p in (os.path.join(d, x) for x in f) if p not in made}


def test_is_the_order_3_spline_with_the_linear_blanks():
    im, (sx, sy) = _sky(), _screens()
    lin = CD.apply_warp(im, sx, sy)
    out = HR.resample(im, sx, sy, lin)
    want = map_coordinates(np.nan_to_num(im), [GY + sy, GX + sx], order=3, mode='constant', cval=0.)
    ok = np.isfinite(out)
    assert (ok == np.isfinite(lin)).all() and not ok.all() and np.array_equal(out[ok], want[ok])
    zero = HR.resample(im, 0 * sx, 0 * sy, im)
    assert np.allclose(zero[10:-10, 10:-10], im[10:-10, 10:-10], atol=2e-5)


def test_equals_the_multi_night_dewarp():
    MD = pytest.importorskip('exopipe.phase3.lib.dewarp.master_dewarp')
    im, (sx, sy) = _sky(), _screens()
    assert np.array_equal(HR.resample(im, sx, sy, CD.apply_warp(im, sx, sy)), MD.resample(im, sx, sy), equal_nan=True)
    assert HR.METHOD == MD.RESAMPLE_METHOD


def _peak(a):
    """Height of the source from the second-order polynomial of log(image) in the 3 x 3 pixels around the brightest."""
    y, x = np.unravel_index(np.nanargmax(a), a.shape)
    v = np.log(a[y - 1:y + 2, x - 1:x + 2]).astype(float)
    top = v[1, 1]
    for p, q in ((v[1, 0], v[1, 2]), (v[0, 1], v[2, 1])):
        top += (q - p) ** 2 / (8 * (2 * v[1, 1] - p - q))
    return np.exp(top)


def test_keeps_the_peak_and_the_flux():
    im, half = _sky(), np.full((N, N), .5)
    lin = CD.apply_warp(im, half, half * 0)
    cub, box = HR.resample(im, half, half * 0, lin), np.s_[36:60, 36:60]
    assert abs(_peak(cub) / _peak(im) - 1) < .02
    assert _peak(lin) / _peak(im) < .95
    assert abs(cub[box].sum() / im[box].sum() - 1) < 5e-3 and abs(lin[box].sum() / im[box].sum() - 1) < 5e-3


def test_an_hour(tmp_path):
    w, made = _hour(tmp_path)
    before, heads = _others(w, made), {p: fits.getheader(p) for p in made}
    assert HR.resample_hour(w, ['73MHz', '82MHz'], LOG, max_workers=4) == len(made) == 12
    assert _others(w, made) == before
    for p, (im, sx, sy) in made.items():
        with fits.open(p) as h:
            want = HR.resample(im, sx.astype(np.float32), sy.astype(np.float32), CD.apply_warp(im, sx, sy))
            assert np.allclose(h[0].data, want, equal_nan=True, rtol=0, atol=1e-5)
            assert h[0].header[HR.CARD] == 'cubic-spline'
            assert all(h[0].header[k] == heads[p][k] for k in heads[p])


def test_a_subband_dewarped_by_optical_flow_is_left(tmp_path):
    w, made = _hour(tmp_path, field=False)
    before = {p: _md5(p) for p in made}
    assert HR.resample_hour(w, ['73MHz', '82MHz'], LOG) == 0 and {p: _md5(p) for p in made} == before


def test_refusals(tmp_path):
    w, made = _hour(tmp_path, bands=('73MHz',))
    d = os.path.join(w, 'Dewarp_Diagnostics')
    CD._save_warp_screen(*_screens(.5), WCS(naxis=2), '73MHz', d, 'rbf', 'mq', 9, LOG, work_dir=w)
    before = {p: _md5(p) for p in made}
    with pytest.raises(HR.ResampleRefused, match='6 of 6 .* not the shift field'):
        HR.resample_hour(w, ['73MHz'], LOG)
    assert {p: _md5(p) for p in made} == before
    CD._save_warp_screen(*_screens(), WCS(naxis=2), '73MHz', d, 'rbf', 'mq', 9, LOG, work_dir=w)
    gone = sorted(made)[0].replace('_dewarped.fits', '.fits')
    os.rename(gone, gone + '.away')
    with pytest.raises(HR.ResampleRefused, match='1 of 6'):
        HR.resample_hour(w, ['73MHz'], LOG)
    with pytest.raises(HR.ResampleRefused, match='already resampled'):
        HR.resample_hour(w, ['73MHz'], LOG)


def test_a_rerun_starts_from_the_cascades_own_images(tmp_path):
    w, made = _hour(tmp_path)
    before = _others(w, made)
    assert HR.remove_resampled(w, ['73MHz', '82MHz'], LOG) == 0 and all(os.path.exists(p) for p in made)
    HR.resample_hour(w, ['73MHz'], LOG)
    assert HR.remove_resampled(w, ['73MHz', '82MHz'], LOG) == 6
    assert all(os.path.exists(p) == ('82MHz' in p) for p in made) and _others(w, made) == before


def test_the_controller_runs_it_after_the_cascade():
    text = open(os.path.join(REPO, 'exopipe', 'phase2', 'phase2_controller.py')).read()
    order = [text.index(q) for q in ('hourly_resample.remove_resampled(work_dir', 'dewarp_results = run_cascade_dewarping(',
                                     'dewarp_imaged_only(work_dir, _also', 'hourly_resample.resample_hour(work_dir, [sb',
                                     'hourly_resample.resample_hour(work_dir, _also',
                                     'run_flux_check(work_dir)')]
    assert order == sorted(order)


# (viii) the difference with a 10-minute image -------------------------------------------------------------------------------
def _get(p):
    with fits.open(p, memmap=False) as h:
        return h[0].data.squeeze(), h[0].header


def _pair(tmp_path, sb, name='T-image'):
    w, _ = _hour(tmp_path, bands=(sb,))
    HR.resample_hour(w, [sb], LOG)
    return w, *(os.path.join(w, sb, 'I', cat, f'{name}_dewarped.fits') for cat in ('deep', '10min'))


@pytest.mark.parametrize('sb,name', [('73MHz', 'T-image'), ('73MHz', 'T-image.pbcorr'), ('13MHz', 'T-image.pbcorr')])
def test_a_steady_source_leaves_nothing_in_the_difference(tmp_path, sb, name):
    w, hour, ten = _pair(tmp_path, sb, name)
    before = _others(w, {})
    (cubic, hh), (tenmin, th) = _get(hour), _get(ten)
    data, head = HR.hour_image_for_difference(hour, cubic, hh, th)
    top = _peak(tenmin)
    assert np.nanmax(np.abs(tenmin - data)) < .015 * top and np.nanmax(np.abs(tenmin - cubic)) > .03 * top
    assert (np.isfinite(data) == np.isfinite(cubic)).all() and data.dtype == cubic.dtype
    assert HR.CARD not in head and hh[HR.CARD] == HR.METHOD and all(head[k] == hh[k] for k in head)
    assert _others(w, {}) == before
    other, _ = _get(hour.replace(name, {'T-image': 'T-image.pbcorr', 'T-image.pbcorr': 'T-image'}[name]))
    assert np.nanmax(np.abs(tenmin - other)) > .4 * top        # the plain and the beam-corrected image cannot be mixed up


def test_two_images_of_one_kind_are_subtracted_as_they_are(tmp_path):
    for sb in ('73MHz', 'Red'):
        for card in ({}, {HR.CARD: HR.METHOD}):
            a, h = np.ones((4, 4)), fits.Header(card)
            got = HR.hour_image_for_difference(str(tmp_path / 'none' / sb / 'I' / 'deep' / 'x_dewarped.fits'), a, h, fits.Header(card))
            assert got[0] is a and got[1] is h


def test_differences_that_are_refused(tmp_path):
    def why(hour, ten, folder='Red', name='Red_I_deep_dewarped_20250110_LST07h.fits'):
        return HR.difference_refusal(f'/w/{folder}/I/deep/{name}', fits.Header({HR.CARD: hour} if hour else {}),
                                     fits.Header({HR.CARD: ten} if ten else {}))
    assert 'a band stack' in why(HR.METHOD, None) and 'a band stack' in why(None, HR.METHOD)
    assert 'a band stack' in why(HR.MIXED, None) and 'a band stack' in why(HR.MIXED, HR.MIXED)
    assert why(None, None) is None and why(HR.METHOD, HR.METHOD) is None and why(HR.METHOD, None, '73MHz', 'T_dewarped.fits') is None
    assert 'only the linear image' in why(None, HR.METHOD, '73MHz', 'T_dewarped.fits')
    w, hour, ten = _pair(tmp_path, '73MHz')
    args = (hour, *_get(hour), _get(ten)[1])
    field, = [os.path.join(d, f) for d, _, fs in os.walk(w) for f in fs if f.endswith('_warp_screen.fits')]
    CD._save_warp_screen(*(s + 3 for s in _screens()), WCS(naxis=2), '73MHz', os.path.join(w, 'Dewarp_Diagnostics'), 'rbf', 'mq', 9, LOG, work_dir=w)
    with pytest.raises(HR.DifferenceRefused, match='not the shift field'):
        HR.hour_image_for_difference(*args)
    os.remove(field)
    with pytest.raises(HR.DifferenceRefused, match='without its shift field'):
        HR.hour_image_for_difference(*args)


class _Stop(Exception):
    pass


def test_the_stokes_i_search_compares_images_of_one_kind(tmp_path, monkeypatch):
    from exopipe.phase3.lib.search import search_i
    w, hour, ten = _pair(tmp_path, '73MHz')
    for p in (hour, ten):
        with fits.open(p, mode='update', memmap=False) as h:
            h[0].header.update({'CTYPE1': 'RA---SIN', 'CRVAL1': 10., 'CRPIX1': 49., 'CDELT1': -.04, 'CTYPE2': 'DEC--SIN', 'CRVAL2': 40.,
                                'CRPIX2': 49., 'CDELT2': .04, 'DATE-OBS': '2025-01-10T07:32:43', 'DURATION': 600.})
    got = {}

    def scale(tgt, ref, *a):
        got.update(tgt=tgt.copy(), ref=ref.copy())
        raise _Stop
    monkeypatch.setattr(search_i, 'measure_flux_scale', scale)
    out = sys.stdout
    try:
        with pytest.raises(_Stop):
            search_i.run_search(ten, hour, out_dir=str(tmp_path / 'out'), no_align=True)
    finally:
        sys.stdout = out
    assert np.nanmax(np.abs(got['tgt'] - got['ref'])) < .015 * _peak(got['tgt'])
    band = str(tmp_path / 'Red' / 'I' / 'deep' / 'Red_I_deep_dewarped_20250110_LST07h.fits')
    os.makedirs(os.path.dirname(band))
    os.rename(hour, band)
    try:
        with pytest.raises(HR.DifferenceRefused, match='a band stack'):
            search_i.run_search(ten, band, out_dir=str(tmp_path / 'out'), no_align=True)
        assert not isinstance(sys.stdout, search_i._Tee)
    finally:
        sys.stdout = out


def test_the_photometry_of_13mhz_compares_images_of_one_kind(tmp_path, monkeypatch):
    """The real measurement on the real file names (test_imaged_only_13mhz): a steady source of 10 Jy/beam. The images that are
    not corrected for the primary beam hold it as the array saw it, 4.6 Jy/beam: one of them in the difference shows."""
    import test_imaged_only_13mhz as T13
    sx = sy = np.full((101, 101), .5)

    def write(path):
        end = next(e for e in T13.ENDS[::-1] if path.endswith(e))
        if '_dewarped' in end:
            return
        T13._write(path)
        y, x = np.mgrid[:101, :101]
        with fits.open(path, mode='update', memmap=False) as h:
            peak = 10. if os.sep + 'I' + os.sep in path else .5
            h[0].data[0, 0] = peak * np.exp(-4 * np.log(2) * ((x - 50.5) ** 2 + (y - 50.5) ** 2) / 5. ** 2)
            if '.pbcorr' not in path:
                h[0].data[0, 0] *= _beam(101, 50.5, 50.5)
            data, head = h[0].data.squeeze().copy(), h[0].header.copy()
        fits.writeto(path.replace('.fits', '_dewarped.fits'), CD.apply_warp(data, sx, sy), head)
    real = T13._images

    def images(run, *a, **k):
        real(run, *a, **k)
        CD._save_warp_screen(sx, sy, WCS(naxis=2), T13.SB, os.path.join(run, 'Dewarp_Diagnostics'), 'rbf', 'mq', 9, LOG, work_dir=run)
        assert HR.resample_hour(run, [T13.SB], LOG) == 10
    monkeypatch.setattr(T13, '_images', images)
    flux = {}
    for used in (True, False):
        if not used:                                   # what the table held without the function
            monkeypatch.setattr(HR, 'hour_image_for_difference', lambda path, data, head, ten: (data, head))
        os.makedirs(tmp_path / str(used))
        rows = T13._measure(monkeypatch, tmp_path / str(used), {'HWJ': ['up']}, write=write)
        assert [r['Category'] for r in rows] == ['deep'] + 3 * ['10min'], rows
        flux[used] = [abs(float(r['I_Src_Jy'])) for r in rows]
    assert abs(flux[True][0] - 10) < .3 and max(flux[True][1:]) < .15 and min(flux[False][1:]) > .3, flux


# (ix) band stacks -----------------------------------------------------------------------------------------------------------
def test_a_stack_carries_its_members_card(tmp_path):
    from exopipe.phase2 import phase2_science_agg as SA
    cube, line, raw = {HR.CARD: HR.METHOD}, {}, None                               # raw: not dewarped, by its name
    for k, (members, want) in enumerate([((line, line), None), ((cube, cube), HR.METHOD), ((cube, line), HR.MIXED), ((line, cube), HR.MIXED),
                                         ((cube, raw), HR.METHOD), ((raw, cube), HR.METHOD), ((line, raw), None), ((raw, raw), HR.NOT_RESAMPLED)]):
        paths = []
        for i, card in enumerate(members):
            h = fits.Header({'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN', 'CRPIX1': 8., 'CRPIX2': 8., 'CDELT1': -.04, 'CDELT2': .04,
                             'CRVAL1': 10., 'CRVAL2': 40., 'BMAJ': .1, 'BMIN': .1, 'BPA': 0., 'CRVAL3': 73e6 + i})
            h.update(card or {})
            paths.append(str(tmp_path / f'{k}_{i}-image{"" if card is raw else "_dewarped"}.fits'))
            fits.writeto(paths[-1], np.ones((16, 16), 'f4'), h)
        out = str(tmp_path / f'{k}_stack.fits')
        assert SA._stack_images(paths, [1., 1.], out, 'test')
        assert fits.getheader(out).get(HR.CARD) == want
        bands = {}
        for b, p in zip(('Red', 'Green', 'Blue'), (paths[0], paths[1], paths[1])):      # the Full image takes it from the three bands, not from Blue
            bands[b] = str(tmp_path / f'{k}_{b}_x.fits')
            data, h = fits.getdata(p, header=True)
            HR.image_card(h, p, h)                                                          # as the stack of this one member has it
            fits.writeto(bands[b], data, h)
        assert SA._create_one_full_product((f'I/deep/{k}.fits', bands, dict.fromkeys(bands, 1.), dict.fromkeys(bands, 5), 50e6, 18e6, 85e6, 15,
                                            str(tmp_path / str(k)), ())) is not None
        full, = (tmp_path / str(k) / 'Full').rglob('*.fits')
        assert fits.getheader(str(full)).get(HR.CARD) == want


def _record(task):
    return task['band_label'], [('S', 't', {'Category': 'deep', 'Interval': '', 'n': len(task.get('snapshots_10min') or ())})]


@pytest.mark.parametrize('card,pairs', [({}, 2), ({HR.CARD: HR.METHOD}, 0)])
def test_the_photometry_leaves_out_a_band_of_two_kinds(tmp_path, monkeypatch, caplog, card, pairs):
    from exopipe.phase2 import phase2_controller as PC
    w = str(tmp_path / 'Science_1')
    for pol, cat, names in (('I', 'deep', ('Robust-0', 'Robust-0.75_pbcorr')), ('V', 'deep', ('Robust-0_pbcorr',)),
                            ('I', '10min', ('Robust-0_t0001', 'Robust-0_t0002')), ('V', '10min', ('Robust-0_pbcorr_t0001', 'Robust-0_pbcorr_t0002'))):
        os.makedirs(os.path.join(w, 'Red', pol, cat))
        for n in names:
            h = fits.Header({'BMAJ': .1})
            h.update(card if cat == 'deep' else {})
            fits.writeto(os.path.join(w, 'Red', pol, cat, f'Red_{pol}_{cat}_Taper_{n}_dewarped_20250110_LST07h.fits'), np.ones((4, 4), 'f4'), h)
    targets = str(tmp_path / 'S.csv')
    open(targets, 'w').write('common_name,ra_current,dec_current\nt,10.0,40.0\n')
    got = {}

    class Pool:                                            # the tasks, in this process
        def __init__(self, *a, **k): pass
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def submit(self, f, task):
            got[task['band_label']] = task
            raise _Stop
    monkeypatch.setattr(PC, 'ProcessPoolExecutor', Pool)
    with pytest.raises(_Stop), caplog.at_level(logging.INFO):
        PC.run_all_photometry(w, [], types.SimpleNamespace(targets=[targets], workers=2, debug=False), PC.logger)
    assert len(got['Red']['snapshots_10min'] or ()) == pairs, got
    said = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert len(said) == (pairs == 0) and all(re.search('2 pairs of 10-minute images are not measured.*a band stack', s) for s in said), said


CUBIC, LINEAR, PLAIN, BAND = 'x-image_dewarped.fits', 'y-image_dewarped.fits', 'z-image.fits', 'Red_I_dewarped.fits'


def _nights(tmp_path, kinds, template):
    """Each night's one-hour image aligned by the co-add's own function. Returns (the co-add module, the nights, the template's header)."""
    from exopipe.phase3.lib.masters import coadd as CO
    card = {CUBIC: {HR.CARD: HR.METHOD}, BAND: {HR.CARD: HR.MIXED}}
    head = fits.Header({'BUNIT': 'Jy/beam', **({HR.CARD: template} if template else {})})
    out = []
    for i, name in enumerate(kinds):
        os.makedirs(str(tmp_path / f'n{i}'))
        src, dest = str(tmp_path / f'n{i}' / name), str(tmp_path / 'aligned' / f'2027-01-0{i + 1}_Taper_R0.fits')
        fits.writeto(src, np.full((8, 8), 1. + i, 'f4'), fits.Header({'BMAJ': .1, 'BMIN': .1, 'BPA': 0., **card.get(name, {})}))
        assert CO.process_variant_image(src, None, np.ones((8, 8)), head, (8, 8), dest)
        out.append((f'2027-01-0{i + 1}', dest, 1.))
    return CO, out, head


@pytest.mark.parametrize('template', [None, HR.METHOD, HR.MIXED])
@pytest.mark.parametrize('kinds, card', [([CUBIC] * 3, HR.METHOD), ([LINEAR] * 3, None), ([PLAIN] * 3, None),
                                         ([CUBIC, PLAIN, CUBIC], HR.METHOD), ([LINEAR, PLAIN, LINEAR], None)])
def test_a_co_add_says_how_its_nights_were_resampled(tmp_path, kinds, card, template):
    CO, nights, head = _nights(tmp_path, kinds, template)
    assert [fits.getheader(p).get(HR.CARD) for _, p, _ in nights] == [
        {CUBIC: HR.METHOD, LINEAR: None, PLAIN: HR.NOT_RESAMPLED}[k] for k in kinds]
    out = str(tmp_path / 'coadd.fits')
    CO.coadd_inverse_variance([p for _, p, _ in nights], [1., 1., 1.], out, head, sigclip=False)
    assert fits.getheader(out).get(HR.CARD) == card and np.allclose(fits.getdata(out), 2.)
    assert head.get(HR.CARD) == template                                       # the caller's header is not changed
    assert CO.write_loo_masters(nights, out, str(tmp_path / 'loo'), 'I.fits') == 3
    assert {fits.getheader(str(tmp_path / 'loo' / f)).get(HR.CARD) for f in os.listdir(str(tmp_path / 'loo'))} == {card}


@pytest.mark.parametrize('kinds, named', [([CUBIC, LINEAR, CUBIC], 'linear: 1, e.g. 2027-01-02_Taper_R0.fits'),
                                          ([LINEAR, LINEAR, CUBIC], f'{HR.METHOD}: 1, e.g. 2027-01-03_Taper_R0.fits'),
                                          ([CUBIC, PLAIN, BAND], 'mixed: 1, e.g. 2027-01-03_Taper_R0.fits'),
                                          ([BAND] * 3, 'mixed: 3')])
def test_a_co_add_of_two_kinds_is_refused(tmp_path, kinds, named):
    CO, nights, head = _nights(tmp_path, kinds, None)
    out = str(tmp_path / 'coadd.fits')
    with pytest.raises(HR.CoaddRefused, match=re.escape(named)):
        CO.coadd_inverse_variance([p for _, p, _ in nights], [1., 1., 1.], out, head, sigclip=False)
    assert not os.path.exists(out)


def test_a_band_that_was_not_dewarped_goes_with_either(tmp_path):
    """Nights of a band: one of the spline's, one with members not dewarped (its card), one of the time before the card. The band
    images of before have no card and, with one member not dewarped, no "dewarped" in the name: linear."""
    from exopipe.phase3.lib.masters import coadd as CO
    head = fits.Header({'BUNIT': 'Jy/beam'})

    def night(i, name, card):
        src, dest = str(tmp_path / f'{i}_{name}'), str(tmp_path / 'aligned' / f'{i}.fits')
        fits.writeto(src, np.ones((8, 8), 'f4'), fits.Header({'BMAJ': .1, 'BMIN': .1, 'BPA': 0., **card}))
        assert CO.process_variant_image(src, None, np.ones((8, 8)), head, (8, 8), dest)
        return dest
    spline = [night(i, 'Green_I_deep_Taper_Robust-0.75_dewarped_x.fits', {HR.CARD: HR.METHOD}) for i in (1, 2)]
    raw = night(3, 'Green_I_deep_Taper_Robust-0.75_x.fits', {HR.CARD: HR.NOT_RESAMPLED})
    old = night(4, 'Green_I_deep_Taper_Robust-0.75_x.fits', {})
    out = str(tmp_path / 'coadd.fits')
    CO.coadd_inverse_variance(spline + [raw], [1., 1., 1.], out, head, sigclip=False)
    assert fits.getheader(out)[HR.CARD] == HR.METHOD
    with pytest.raises(HR.CoaddRefused, match='linear: 1, e.g. 4.fits'):
        CO.coadd_inverse_variance(spline + [old], [1., 1., 1.], str(tmp_path / 'no.fits'), head, sigclip=False)
    # the difference with a linear 10-minute stack is taken as before the card
    hour, tenmin = fits.Header({HR.CARD: HR.NOT_RESAMPLED}), fits.Header()
    assert HR.difference_refusal(raw, hour, tenmin) is None and HR.hour_image_for_difference(raw, 'data', hour, tenmin) == ('data', hour)


def _provisional(tmp_path, monkeypatch, cards, off=()):
    """The provisional stage of a new cell (no co-add yet: its first night is the reference) on small images, with stand-ins for the
    measurements. Returns the card of the co-add, or the refusal."""
    from exopipe.phase3.lib.masters import coadd as CO, membership as MB
    cell = tmp_path / '04h_41MHz'
    os.makedirs(str(cell / 'flow'), exist_ok=True)
    dates = []
    for i, card in enumerate(cards):
        d, n = f'2027-01-0{i + 1}', 24 if i in off else 20
        folder = tmp_path / 'src' / d
        os.makedirs(str(folder), exist_ok=True)
        p = str(folder / f'41MHz-I-Taper-Robust-0.75-{d}-image_dewarped.fits')
        fits.writeto(p, np.random.RandomState(i).normal(1, 1, (n, n)).astype('f4'), fits.Header({
            'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN', 'CRPIX1': n / 2, 'CRPIX2': n / 2, 'CDELT1': -.04, 'CDELT2': .04, 'CRVAL1': 10.,
            'CRVAL2': 40., 'BMAJ': .2, 'BMIN': .2, 'BPA': 0., 'BUNIT': 'Jy/beam', **card}), overwrite=True)
        dates.append((d, str(folder), p))
    head, shape = CO.build_template_header(dates[0][2] if 0 not in off else dates[1][2])
    for name, value in dict(
            _workdir_base=lambda: str(tmp_path), _ensure_reference_fingerprint=lambda *a: None, discover_dates=lambda *a: dates,
            admit_night=lambda *a: True, _select_reference=lambda *a: dates[0], _grid_refused_dates=lambda *a: {}, _flow_freshness=lambda *a: [],
            _modal_grid_template=lambda *a: (head, shape), _off_grid=lambda d, p, s: int(d[-1]) - 1 in off, _reference_astrom_ok=lambda *a, **k: True,
            get_midpoint_time=lambda *a: None, measure_flux_scale=lambda *a: (None, [1., 0., 0.], 20), _require_flow=lambda *a: None,
            _night_flux_dc=lambda *a: (1., 1.), find_stokes_v_deep_image=lambda *a: None, CUTOVER_DATE='2020-01-01',
            coadd_beam_gate=lambda *a: (set(), None)).items():
        monkeypatch.setattr(CO, name, value)
    monkeypatch.setattr(MB, 'write_verdict', lambda *a: None)
    try:
        CO.run_provisional_lst_freq('04h', '41', set())
    except HR.CoaddRefused as e:
        return str(e)
    return fits.getheader(str(cell / 'coadd_provisional' / 'I_deep_Taper_R075_41MHz.fits')).get(HR.CARD)


SPLINE = {HR.CARD: HR.METHOD}


@pytest.mark.parametrize('cards, off, want', [
    ([SPLINE] * 4, (), HR.METHOD), ([{}] * 4, (), None),
    ([SPLINE, {}, {}, {}], (), f'{HR.METHOD}: 1, e.g. 2027-01-01_aligned_I.fits'), ([{}, SPLINE, SPLINE, SPLINE], (), 'linear: 1, e.g. 2027-01-01_aligned_I.fits'),
    ([SPLINE] * 4, (0, 2), HR.METHOD), ([{}] * 4, (0, 2), None),                    # the reference and another night on another pixel grid
    ([SPLINE, SPLINE, {}, SPLINE], (2,), 'linear: 1, e.g. 2027-01-03_aligned_I.fits')])
def test_the_provisional_stage_knows_every_night(tmp_path, monkeypatch, cards, off, want):
    got = _provisional(tmp_path, monkeypatch, cards, off)
    assert (want in got) if want and ': 1, ' in want else (got == want), got       # the refusal's text, or the card


@pytest.mark.parametrize('off', [(), (2,)])
def test_a_night_made_again_is_read_again(tmp_path, monkeypatch, off):
    assert 'linear: 1' in _provisional(tmp_path, monkeypatch, [SPLINE, SPLINE, {}, SPLINE], off)
    for p in (tmp_path / '04h_41MHz' / 'prep').iterdir():                           # the refused build was some time ago
        os.utime(str(p), (1e9, 1e9))
    assert _provisional(tmp_path, monkeypatch, [SPLINE] * 4, off) == HR.METHOD


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
