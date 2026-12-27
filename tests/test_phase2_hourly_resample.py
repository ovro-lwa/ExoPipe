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
  (vii)  phase2_controller runs it after the cascade and before anything reads the dewarped images."""
import hashlib
import logging
import os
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


def _md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def _hour(tmp_path, bands=('73MHz', '82MHz'), field=True):
    """A work directory as the cascade leaves it. Returns (its path, {dewarped image: undewarped array})."""
    w, made = str(tmp_path / '07h' / '2025-01-10' / 'Science_1'), {}
    for k, b in enumerate(bands):
        sx, sy = _screens(.3 + .1 * k)
        for pol in 'IV':
            for cat in ('deep', '10min'):
                d = os.path.join(w, b, pol, cat)
                os.makedirs(d)
                for i, name in enumerate(('T-image', 'T-image.pbcorr')):
                    im = _sky(10 * k + i)
                    h = fits.Header()
                    h['BMAJ'], h['OBJECT'] = .1, f'{b}{pol}{name}'
                    p = os.path.join(d, name + '.fits')
                    fits.writeto(p, im, h)
                    fits.writeto(p.replace('.fits', '_dewarped.fits'), CD.apply_warp(im, sx, sy), h)
                    if cat == 'deep':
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
    assert HR.resample_hour(w, ['73MHz', '82MHz'], LOG, max_workers=4) == len(made) == 8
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
    with pytest.raises(HR.ResampleRefused, match='4 of 4 .* not the shift field'):
        HR.resample_hour(w, ['73MHz'], LOG)
    assert {p: _md5(p) for p in made} == before
    CD._save_warp_screen(*_screens(), WCS(naxis=2), '73MHz', d, 'rbf', 'mq', 9, LOG, work_dir=w)
    gone = sorted(made)[0].replace('_dewarped.fits', '.fits')
    os.rename(gone, gone + '.away')
    with pytest.raises(HR.ResampleRefused, match='1 of 4'):
        HR.resample_hour(w, ['73MHz'], LOG)
    with pytest.raises(HR.ResampleRefused, match='already resampled'):
        HR.resample_hour(w, ['73MHz'], LOG)


def test_a_rerun_starts_from_the_cascades_own_images(tmp_path):
    w, made = _hour(tmp_path)
    before = _others(w, made)
    assert HR.remove_resampled(w, ['73MHz', '82MHz'], LOG) == 0 and all(os.path.exists(p) for p in made)
    HR.resample_hour(w, ['73MHz'], LOG)
    assert HR.remove_resampled(w, ['73MHz', '82MHz'], LOG) == 4
    assert all(os.path.exists(p) == ('82MHz' in p) for p in made) and _others(w, made) == before


def test_the_controller_runs_it_after_the_cascade():
    text = open(os.path.join(REPO, 'exopipe', 'phase2', 'phase2_controller.py')).read()
    order = [text.index(q) for q in ('hourly_resample.remove_resampled(work_dir', 'dewarp_results = run_cascade_dewarping(',
                                     'hourly_resample.resample_hour(work_dir', 'run_flux_check(work_dir)')]
    assert order == sorted(order)


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
