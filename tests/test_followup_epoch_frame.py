#!/usr/bin/env python3
"""STANDING TEST - a follow-up product of a 10-minute candidate carries its discovery frame's own time block and the
frequency of the one Phase-2 10-minute image inside that block.

Rules: every product carries its OWN time block (~/.claude/CLAUDE.md section 3); a product made from one night's image carries
that image's own frequency (Gregg 2026-12-11). Before 2026-12-11 followup/resolve.epoch_times took the night's FIRST
10-minute Phase-2 image for every bin (phase2_image returns the first hit), so a bin-k candidate's dossier FITS carried the
first frame's DATE-OBS / DATE-END (rank 1, 06h Green 2025-01-10 bin 4: 06:32:52.5 instead of its own 07:12:39.9).

Asserts, on a synthetic night (one Science dir; a 50 MHz V and I 10-minute series of three images 600 s apart, the frequency
axis differing per image) and discovery frames cut like the bundle's (bin k's own DATE-OBS / DATE-END / INTTIME):
  (i)   epoch_times(..., '10min', frame=<bin k frame>) is that frame's own block, for k = 0, 1, 2;
  (ii)  epoch_frequency(..., '10min', times=<that block>) is image k's own frequency (FREQSRC names it), V and I;
  (iii) no frame, or a frame without DATE-END: no time block (the dossier then writes no conformant FITS); epoch_frequency
        without a block, with a block holding no image's midpoint, or with one holding two, is refused (OwnFrequencyRefused);
  (iv)  deep cadence is unchanged: the night's Phase-2 deep image.
The real bundle (pinned_inputs/followup_20261116/top50_allsky_tmp, 48 ten-minute candidates) was checked by hand on
2026-12-11: every frame has its block, exactly one image per Stokes lies inside it, and it is image bin+1 in every case.

Run standalone:  python tests/test_followup_epoch_frame.py
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time

T0 = Time('2024-12-29T11:00:00', scale='utc')
AXES = [50.10e6, 50.20e6, 50.30e6]            # each image's own frequency axis (Hz)


def _iso(t):
    return t.isot


def _night(root):
    sci = root / '10h' / '2024-12-29' / 'Science_20260101_000000'
    for s in ('V', 'I'):
        d = sci / '50MHz' / s / '10min'
        d.mkdir(parents=True)
        for k, f in enumerate(AXES):
            t0 = T0 + k * 600.0 / 86400.0
            h = fits.Header()
            h['CTYPE3'], h['CRVAL3'], h['RESTFRQ'] = 'FREQ', f, f
            h['DATE-OBS'], h['DATE-END'], h['INTTIME'] = _iso(t0), _iso(t0 + 590.0 / 86400.0), 590.0
            fits.writeto(d / f'50MHz-{s}-Taper-600s-Robust-0-t{k + 1:04d}-image_dewarped.fits',
                         np.zeros((2, 2), np.float32), h)
    dd = sci / '50MHz' / 'V' / 'deep'
    dd.mkdir(parents=True)
    h = fits.Header()
    h['CTYPE3'], h['CRVAL3'], h['RESTFRQ'] = 'FREQ', 50.2e6, 50.2e6
    h['DATE-OBS'], h['DATE-END'], h['INTTIME'] = _iso(T0), _iso(T0 + 1790.0 / 86400.0), 1790.0
    fits.writeto(dd / '50MHz-V-Taper-1790s-Robust-0-image_dewarped.fits', np.zeros((2, 2), np.float32), h)


def _frame(tmp_path, k, start=None, end=None):
    t0 = T0 + k * 600.0 / 86400.0
    h = fits.Header()
    h['DATE-OBS'] = start or _iso(t0)
    if end is not False:
        h['DATE-END'] = end or _iso(t0 + 590.0 / 86400.0)
    h['INTTIME'] = 590.0
    p = tmp_path / f'rank01_10h_50MHz_2024-12-29_10min_bin{k}_Vresidual_{abs(hash((start, end))) % 1000}.fits'
    fits.writeto(p, np.zeros((2, 2), np.float32), h, overwrite=True)
    return str(p)


@pytest.fixture
def R(tmp_path, monkeypatch):
    from exopipe.phase3.followup import config as C
    from exopipe.phase3.followup import resolve
    _night(tmp_path / 'arch')
    monkeypatch.setattr(C, 'PHASE2_ARCHIVE', str(tmp_path / 'arch'))
    monkeypatch.setattr(C, 'PHASE2_FAST', str(tmp_path / 'fast'))
    return resolve


def test_ten_minute_frame_has_its_own_time_and_frequency(R, tmp_path):
    for k, f in enumerate(AXES):
        t0 = T0 + k * 600.0 / 86400.0
        times = R.epoch_times('10h', '2024-12-29', '50MHz', '10min', frame=_frame(tmp_path, k))
        assert times == (_iso(t0), _iso(t0 + 590.0 / 86400.0), 590.0), (k, times)
        for s in ('V', 'I'):
            fq = R.epoch_frequency('10h', '2024-12-29', '50MHz', s, '10min', times=times)
            assert fq['CRVAL3'] == f and fq['RESTFRQ'] == f and f't{k + 1:04d}' in fq['FREQSRC'], (k, s, fq)


def test_no_block_no_image_two_images(R, tmp_path):
    from exopipe.phase3.core import products as pp
    assert R.epoch_times('10h', '2024-12-29', '50MHz', '10min') == (None, None, None)
    assert R.epoch_times('10h', '2024-12-29', '50MHz', '10min', frame=_frame(tmp_path, 1, end=False)) == (None, None, None)
    late = T0 + 3 * 3600.0 / 86400.0
    two = (_iso(T0), _iso(T0 + 1200.0 / 86400.0), 1190.0)               # holds images 0 and 1
    for times, why in (((None, None, None), 'no Phase-2 image'), ((_iso(late), _iso(late + 0.006), 590.0), 'no Phase-2 image'),
                       (two, '2 Phase-2 10-minute images')):
        with pytest.raises(pp.OwnFrequencyRefused, match=why):
            R.epoch_frequency('10h', '2024-12-29', '50MHz', 'V', '10min', times=times)


def test_deep_unchanged(R):
    start, end, it = R.epoch_times('10h', '2024-12-29', '50MHz', 'deep')
    assert (start, it) == (_iso(T0), 1790.0), (start, it)
    assert R.epoch_frequency('10h', '2024-12-29', '50MHz', 'V', 'deep')['CRVAL3'] == 50.2e6


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q']))
