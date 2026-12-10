#!/usr/bin/env python3
"""STANDING TEST - Phase 2 pb_correct evaluates the beam at the image's own frequency, or refuses (2026-12-10).

Until 2026-12-10 apply_pb_correction read `header.get('CRVAL3', header.get('RESTFRQ', 50e6))`: a header with neither key
got the beam at an assumed 50 MHz, and CRVAL3 was used whatever axis 3 was. Asserts:
  (i)   the frequency is the CRVAL of the axis whose CTYPE is FREQ (axis 3 as wsclean writes it, or any other axis);
  (ii)  without a FREQ axis, RESTFRQ;
  (iii) a header with neither, a FREQ axis without its CRVAL, or a zero / negative / non-finite value is refused (ValueError);
  (iv)  apply_pb_correction on an image without a frequency writes no .pbcorr file and never loads the beam;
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


def _image_header(freq_axis=3, freq=20.29e6, restfrq=None, crval=True):
    h = fits.Header()
    h['NAXIS'] = 4
    for i, n in enumerate((8, 8, 1, 1), start=1):
        h[f'NAXIS{i}'] = n
    h['CTYPE1'], h['CRVAL1'], h['CRPIX1'], h['CDELT1'] = 'RA---SIN', 150.0, 4.5, -0.5
    h['CTYPE2'], h['CRVAL2'], h['CRPIX2'], h['CDELT2'] = 'DEC--SIN', 37.2, 4.5, 0.5
    other = 4 if freq_axis == 3 else 3
    if freq_axis:
        h[f'CTYPE{freq_axis}'], h[f'CRPIX{freq_axis}'], h[f'CDELT{freq_axis}'] = 'FREQ', 1.0, 4.59e6
        if crval:
            h[f'CRVAL{freq_axis}'] = freq
    h[f'CTYPE{other}'], h[f'CRVAL{other}'], h[f'CRPIX{other}'], h[f'CDELT{other}'] = 'STOKES', 1.0, 1.0, 1.0
    if restfrq is not None:
        h['RESTFRQ'] = restfrq
    h['DATE-OBS'] = '2025-01-10T08:00:00'
    return h


def _refused(h):
    try:
        PC.image_frequency_hz(h)
    except ValueError as e:
        assert 'refused' in str(e), e
        return True
    return False


def test_freq_axis_3_as_wsclean_writes_it():
    assert PC.image_frequency_hz(_image_header()) == 20.29e6


def test_freq_axis_4_with_stokes_on_axis_3():
    h = _image_header(freq_axis=4, freq=73.5e6)
    assert h['CRVAL3'] == 1.0 and PC.image_frequency_hz(h) == 73.5e6


def test_freq_axis_wins_over_restfrq():
    assert PC.image_frequency_hz(_image_header(restfrq=50e6)) == 20.29e6


def test_restfrq_without_a_freq_axis():
    h = _image_header(freq_axis=None, restfrq=41.3e6)
    assert PC.image_frequency_hz(h) == 41.3e6


def test_no_frequency_is_refused():
    assert _refused(_image_header(freq_axis=None))


def test_freq_axis_without_crval_is_refused():
    assert _refused(_image_header(crval=False))


def test_bad_values_are_refused():
    for v in (0.0, -1.0):
        assert _refused(_image_header(freq=v)), v
    for v in (float('nan'), float('inf')):  # FITS cards cannot hold these; a mapping stands in for the header
        h = dict(_image_header())
        h['CRVAL3'] = v
        assert _refused(h), v
    assert _refused(_image_header(freq_axis=None, restfrq='fifty'))


def _write(d, h):
    path = os.path.join(d, 'img-image.fits')
    fits.writeto(path, np.ones((1, 1, 8, 8), dtype=np.float32), h, overwrite=True)
    return path


def test_apply_without_frequency_writes_nothing_and_loads_no_beam():
    del CALLS[:]
    PC._beam_model = None
    with tempfile.TemporaryDirectory() as d:
        PC.apply_pb_correction(_write(d, _image_header(freq_axis=None)))
        assert sorted(os.listdir(d)) == ['img-image.fits'], os.listdir(d)
    assert CALLS == [], CALLS


def test_apply_with_frequency_uses_it():
    del CALLS[:]
    PC._beam_model = None
    with tempfile.TemporaryDirectory() as d:
        PC.apply_pb_correction(_write(d, _image_header(freq_axis=4, freq=55.2e6)))
        out = os.path.join(d, 'img-image.pbcorr.fits')
        assert os.path.exists(out), os.listdir(d)
        with fits.open(out) as hd:
            data, hdr = np.array(hd[0].data), hd[0].header
    assert CALLS == [('load', '/stub/beam.h5'), ('response', 55.2e6)], CALLS
    assert hdr['PBCORR'] is True and np.allclose(data, 2.0)


TESTS = [test_freq_axis_3_as_wsclean_writes_it, test_freq_axis_4_with_stokes_on_axis_3, test_freq_axis_wins_over_restfrq,
         test_restfrq_without_a_freq_axis, test_no_frequency_is_refused, test_freq_axis_without_crval_is_refused,
         test_bad_values_are_refused, test_apply_without_frequency_writes_nothing_and_loads_no_beam,
         test_apply_with_frequency_uses_it]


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
