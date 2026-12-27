#!/usr/bin/env python3
"""STANDING TEST - Phase 2 pb_correct evaluates the beam at the image's own frequency, or refuses (2026-12-10).

Until 2026-12-10 apply_pb_correction read `header.get('CRVAL3', header.get('RESTFRQ', 50e6))`: a header with neither key
got the beam at an assumed 50 MHz, and CRVAL3 was used whatever axis 3 was. Asserts:
  (i)   the frequency is the CRVAL of the frequency axis (a CTYPEn containing FREQ: axis 3 as wsclean writes it, any other
        axis, a squeezed header with NAXIS = 2 that kept its axis-3 cards, FREQ-LSR), in its CUNITn (Hz when absent);
  (ii)  without a frequency axis, RESTFRQ, else RESTFREQ, else OBSFREQ (the keywords validate_fits_headers accepts);
  (iii) refused (FrequencyRefused, a ValueError, with a message naming the cause): no frequency; a frequency axis without its
        CRVAL; a unit that is not a frequency unit; a value that is not a number; a value outside the correlator band
        (zero, negative, non-finite, 1.0 Hz from a Stokes axis, 50 read as Hz);
  (iv)  apply_pb_correction on an image without a frequency RAISES the refusal, writes no .pbcorr file and never loads
        the beam;
  (v)   on an image with a frequency it passes that frequency to the beam and writes the corrected image.
The beam model module (bdsf, h5py, the beam file on Lustre) is replaced by a stub, so this runs without cluster data.
"""
import os
import sys
import tempfile
import types

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import exopipe  # noqa: E402,F401  (turns astropy memory maps off)
from astropy.io import fits  # noqa: E402

CALLS = []


class _StubBeam:
    def __init__(self, path):
        CALLS.append(('load', path))

    def get_response(self, ra, dec, obs_date, freq_hz):
        CALLS.append(('response', freq_hz))
        return np.full(np.shape(ra), 0.5)


_stub = types.ModuleType('exopipe.phase2.extractor_pb_75')
_stub.BeamModel = _StubBeam
_stub.BEAM_PATH = '/stub/beam.h5'
sys.modules['exopipe.phase2.extractor_pb_75'] = _stub
from exopipe.phase2 import pb_correct as PC  # noqa: E402


def _image_header(freq_axis=3, freq=20.29e6, restfrq=None, crval=True, naxis=4, ctype='FREQ', cunit=None):
    h = fits.Header()
    h['NAXIS'] = naxis
    for i, n in enumerate((8, 8, 1, 1)[:naxis], start=1):
        h[f'NAXIS{i}'] = n
    h['CTYPE1'], h['CRVAL1'], h['CRPIX1'], h['CDELT1'] = 'RA---SIN', 150.0, 4.5, -0.5
    h['CTYPE2'], h['CRVAL2'], h['CRPIX2'], h['CDELT2'] = 'DEC--SIN', 37.2, 4.5, 0.5
    other = 4 if freq_axis == 3 else 3
    if freq_axis:
        h[f'CTYPE{freq_axis}'], h[f'CRPIX{freq_axis}'], h[f'CDELT{freq_axis}'] = ctype, 1.0, 4.59e6
        if crval:
            h[f'CRVAL{freq_axis}'] = freq
        if cunit is not None:
            h[f'CUNIT{freq_axis}'] = cunit
    h[f'CTYPE{other}'], h[f'CRVAL{other}'], h[f'CRPIX{other}'], h[f'CDELT{other}'] = 'STOKES', 1.0, 1.0, 1.0
    if restfrq is not None:
        h['RESTFRQ'] = restfrq
    h['DATE-OBS'] = '2025-01-10T08:00:00'
    return h


def _refused(h, cause):
    try:
        PC.image_frequency_hz(h)
    except PC.FrequencyRefused as e:
        assert isinstance(e, ValueError) and 'refused' in str(e) and cause in str(e), (cause, str(e))
        return True
    return False


def test_freq_axis_3_as_wsclean_writes_it():
    assert PC.image_frequency_hz(_image_header()) == 20.29e6


def test_freq_axis_4_with_stokes_on_axis_3():
    h = _image_header(freq_axis=4, freq=73.5e6)
    assert h['CRVAL3'] == 1.0 and PC.image_frequency_hz(h) == 73.5e6


def test_freq_axis_wins_over_restfrq():
    assert PC.image_frequency_hz(_image_header(restfrq=50e6)) == 20.29e6


def test_squeezed_header_keeps_its_axis_3_cards():
    h = _image_header(naxis=2)
    assert h['NAXIS'] == 2 and 'NAXIS3' not in h and PC.image_frequency_hz(h) == 20.29e6


def test_freq_lsr_and_units():
    assert PC.image_frequency_hz(_image_header(ctype='FREQ-LSR', freq=32.1e6)) == 32.1e6
    assert PC.image_frequency_hz(_image_header(freq=50.0, cunit='MHz')) == 50e6
    assert PC.image_frequency_hz(_image_header(freq=59000.0, cunit='kHz')) == 59e6
    assert PC.image_frequency_hz(_image_header(freq=0.064, cunit='GHz')) == 64e6
    assert PC.image_frequency_hz(_image_header(freq=46e6, cunit='Hz')) == 46e6


def test_keywords_without_a_freq_axis():
    assert PC.image_frequency_hz(_image_header(freq_axis=None, restfrq=41.3e6)) == 41.3e6
    for k in ('RESTFREQ', 'OBSFREQ'):
        h = _image_header(freq_axis=None)
        h[k] = 69.2e6
        assert PC.image_frequency_hz(h) == 69.2e6, k


def test_no_frequency_is_refused():
    assert _refused(_image_header(freq_axis=None), 'no frequency in the header')


def test_freq_axis_without_crval_is_refused():
    assert _refused(_image_header(crval=False), 'CRVAL3 is missing')


def test_bad_values_are_refused():
    for v in (0.0, -1.0, 1.0, 50.0, 200e6):  # 1.0: a Stokes value; 50.0: MHz written without its unit
        assert _refused(_image_header(freq=v), 'outside the OVRO-LWA band'), v
    for v in (float('nan'), float('inf')):  # FITS cards cannot hold these; a mapping stands in for the header
        h = dict(_image_header())
        h['CRVAL3'] = v
        assert _refused(h, 'outside the OVRO-LWA band'), v
    assert _refused(_image_header(freq_axis=None, restfrq='fifty'), 'is not a number')
    assert _refused(_image_header(cunit='m/s'), 'is not a frequency unit')


def _write(d, h):
    path = os.path.join(d, 'img-image-20241229_114918.fits')
    fits.writeto(path, np.ones((1, 1, 8, 8), dtype=np.float32), h, overwrite=True)
    return path


def test_apply_without_frequency_raises_writes_nothing_and_loads_no_beam():
    del CALLS[:]
    PC._beam_model = None
    with tempfile.TemporaryDirectory() as d:
        path = _write(d, _image_header(freq_axis=None))
        try:
            PC.apply_pb_correction(path)
            raised = None
        except PC.FrequencyRefused as e:
            raised = str(e)
        assert raised and path in raised and 'no frequency in the header' in raised, raised
        assert sorted(os.listdir(d)) == ['img-image-20241229_114918.fits'], os.listdir(d)
    assert CALLS == [], CALLS


def test_apply_with_frequency_uses_it():
    del CALLS[:]
    PC._beam_model = None
    with tempfile.TemporaryDirectory() as d:
        PC.apply_pb_correction(_write(d, _image_header(freq_axis=4, freq=55.2e6)))
        out = os.path.join(d, 'img-image-20241229_114918.pbcorr.fits')
        assert os.path.exists(out), os.listdir(d)
        with fits.open(out) as hd:
            data, hdr = np.array(hd[0].data), hd[0].header
    assert CALLS == [('load', '/stub/beam.h5'), ('response', 55.2e6)], CALLS
    assert hdr['PBCORR'] is True and np.allclose(data, 2.0)


TESTS = [test_freq_axis_3_as_wsclean_writes_it, test_freq_axis_4_with_stokes_on_axis_3, test_freq_axis_wins_over_restfrq,
         test_squeezed_header_keeps_its_axis_3_cards, test_freq_lsr_and_units, test_keywords_without_a_freq_axis,
         test_no_frequency_is_refused, test_freq_axis_without_crval_is_refused, test_bad_values_are_refused,
         test_apply_without_frequency_raises_writes_nothing_and_loads_no_beam, test_apply_with_frequency_uses_it]


def main():
    failed = 0
    for t in TESTS:
        try:
            t()
            print(f'PASS  {t.__name__}')
        except AssertionError as e:
            failed += 1
            print(f'FAIL  {t.__name__}: {e}')
    print(f'{len(TESTS) - failed}/{len(TESTS)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
