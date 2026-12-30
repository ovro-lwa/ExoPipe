#!/usr/bin/env python3
"""STANDING TEST - Phase 1 and Phase 2 correct every hour and 10-minute image with the primary beam at the image's own middle
time (Gregg 2026-12-26: "approved"; 2026-12-27: "a clear error that needs to be fixed for ExoPipe V2"; until then Phase 1 took
the beam at DATE-OBS, the start: 30 minutes early for an hour image).
Asserts:
  (i)    middle_time = DATE-OBS + DURATION / 2 of the header step's time block; refused without a usable DURATION;
  (ii)   the step corrects the Stokes I and V hour and 10-minute images of the given subbands, each at its own middle, writes
         PBTIME, replaces a copy corrected at another time, and touches neither dewarped images nor other files;
  (iii)  refused: an image without the time block (and no older corrected copy is left to be read), a subband without images,
         a write that fails half way (nothing is left under the corrected name), an input that is already corrected (nothing
         is written for it), a dewarped copy of an earlier run whose beam was at the start;
  (iv)   check_beam_times refuses a corrected image, dewarped or not, without PBTIME or with one off its middle, and a
         subband without any corrected image;
  (v)    without obs_time (Phase 1) apply_pb_correction takes the middle time that Phase 1's own renaming step wrote into the
         file name, never DATE-OBS, and writes PBTIME; a name without a time, or with two, is refused and nothing is written;
  (vi)   the controller: Phase 1's corrected copies are not staged; the step stands after the header step and before the
         cascade; --skip_dewarp checks the beam times instead.
The beam model module (bdsf, h5py, the beam file on Lustre) is replaced by a stub, so this runs without cluster data.
"""
import glob
import logging
import os
import sys
import types

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import exopipe  # noqa: E402,F401  (turns astropy memory maps off)
from astropy.io import fits  # noqa: E402
from astropy.time import Time, TimeDelta  # noqa: E402

T0 = Time('2024-12-29T11:19:33.100', scale='utc')


class _StubBeam:
    """The response is the time since T0 in units of 10,000 s plus 0.1, so an image tells which time its beam had."""
    def __init__(self, path):
        pass

    def get_response(self, ra, dec, obs_date, freq_hz):
        return np.full(np.shape(ra), 0.1 + (Time(obs_date, scale='utc') - T0).sec / 1e4)


@pytest.fixture
def PC(monkeypatch):
    stub = types.ModuleType('exopipe.phase2.extractor_pb_75')
    stub.BeamModel, stub.BEAM_PATH = _StubBeam, '/stub/beam.h5'
    monkeypatch.setitem(sys.modules, 'exopipe.phase2.extractor_pb_75', stub)
    monkeypatch.delitem(sys.modules, 'exopipe.phase2.pb_correct', raising=False)
    import importlib
    mod = importlib.import_module('exopipe.phase2.pb_correct')
    yield mod
    sys.modules.pop('exopipe.phase2.pb_correct', None)


def _image(path, start_s, span_s, block=True, **cards):
    h = fits.Header()
    h['CTYPE1'], h['CRVAL1'], h['CRPIX1'], h['CDELT1'] = 'RA---SIN', 150.0, 4.5, -0.5
    h['CTYPE2'], h['CRVAL2'], h['CRPIX2'], h['CDELT2'] = 'DEC--SIN', 37.2, 4.5, 0.5
    h['CTYPE3'], h['CRVAL3'], h['CRPIX3'], h['CDELT3'] = 'FREQ', 57.0e6, 1.0, 4.59e6
    h['DATE-OBS'] = (T0 + TimeDelta(start_s, format='sec')).isot
    if block:
        h['DURATION'] = float(span_s)
    for k, v in cards.items():
        h[k] = v
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fits.writeto(path, np.ones((1, 8, 8), np.float32), h, overwrite=True)
    return path


def _beam_seconds(path):
    """The beam's time in seconds after T0, from the pixels of a corrected image."""
    return (1.0 / float(np.nanmedian(fits.getdata(path, memmap=False))) - 0.1) * 1e4


def _hour(root, sb):
    d = os.path.join(root, sb)
    return {_image(f'{d}/I/deep/{sb}-I-Taper-3590s-R0.75-20241229_114918-image.fits', 0, 3590.0): 1795.0,
            _image(f'{d}/V/deep/{sb}-V-Taper-3590s-R0-20241229_114918-image.fits', 0, 3590.0): 1795.0,
            _image(f'{d}/I/10min/{sb}-I-Taper-602s-R0-20241229_112434-image.fits', 0, 602.0): 301.0,
            _image(f'{d}/V/10min/{sb}-V-Taper-602s-R0-20241229_121413-image.fits', 2979.2, 601.9): 3280.15}


def test_middle_time(PC):
    h = fits.Header([('DATE-OBS', T0.isot), ('DURATION', 3590.0)])
    assert abs((Time(PC.middle_time(h)) - T0).sec - 1795.0) < 0.002
    for bad in (None, 0.0, -5.0, 'long', True):
        h = fits.Header([('DATE-OBS', T0.isot)] + ([('DURATION', bad)] if bad is not None else []))
        with pytest.raises(PC.BeamCorrectionRefused):
            PC.middle_time(h)
    with pytest.raises(PC.BeamCorrectionRefused):
        PC.middle_time(fits.Header([('DURATION', 3590.0)]))


def test_step_corrects_every_image_at_its_middle(PC, tmp_path):
    root, want = str(tmp_path), {}
    for sb in ('55MHz', '73MHz'):
        want.update(_hour(root, sb))
    stale = PC._corrected_name(next(iter(want)))
    _image(stale, 0, 3590.0, PBCORR=True)                                                   # Phase 1's copy, beam at the start
    other = _image(f'{root}/82MHz/I/deep/82MHz-I-Taper-3590s-R0.75-20241229_114918-image.fits', 0, 3590.0)
    dew = _image(f'{root}/55MHz/I/deep/55MHz-I-NoTaper-3590s-R0-20241229_114918-image_dewarped.fits', 0, 3590.0)
    assert PC.correct_hour_at_middle(root, ['55MHz', '73MHz'], logging.getLogger('t'), max_workers=2) == len(want) == 8
    for path, middle in want.items():
        out = PC._corrected_name(path)
        assert abs(_beam_seconds(out) - middle) < 0.05, out
        h = fits.getheader(out)
        assert h['PBCORR'] is True and abs((Time(h['PBTIME']) - T0).sec - middle) < 0.002
        assert 'PBCORR' not in fits.getheader(path) and np.all(fits.getdata(path) == 1.0)    # the image itself is untouched
    assert not os.path.exists(PC._corrected_name(other)) and not os.path.exists(PC._corrected_name(dew))


def test_step_refuses(PC, tmp_path):
    root = str(tmp_path)
    want = _hour(root, '55MHz')
    first = next(iter(want))
    _image(first, 0, 3590.0, block=False)
    _image(PC._corrected_name(first), 0, 3590.0, PBCORR=True)
    with pytest.raises(PC.BeamCorrectionRefused, match='1 of 4 images not corrected'):
        PC.correct_hour_at_middle(root, ['55MHz'], logging.getLogger('t'), max_workers=2)
    assert not os.path.exists(PC._corrected_name(first))
    with pytest.raises(PC.BeamCorrectionRefused, match='41MHz: no image'):
        PC.correct_hour_at_middle(root, ['55MHz', '41MHz'], logging.getLogger('t'), max_workers=2)


def test_an_empty_list_of_subbands_is_refused(PC, tmp_path):
    root = str(tmp_path)
    _hour(root, '55MHz')
    with pytest.raises(PC.BeamCorrectionRefused, match='no subband named'):
        PC.correct_hour_at_middle(root, [], logging.getLogger('t'), max_workers=2)
    with pytest.raises(PC.BeamCorrectionRefused, match='no subband named'):
        PC.check_beam_times(root, [])


def test_the_unfinished_file_is_no_fits_name(PC, tmp_path, monkeypatch):
    """While a corrected image is written, no '*.fits' pattern finds it: the name is changed when it is complete."""
    src = next(iter(_hour(str(tmp_path), '55MHz')))
    folder, before, seen, write = os.path.dirname(src), set(glob.glob(os.path.dirname(src) + '/*.fits')), [], fits.writeto

    def spy(path, *a, **k):
        write(path, *a, **k)
        seen.append((os.path.basename(path), set(glob.glob(folder + '/*.fits')) - before))
    monkeypatch.setattr(fits, 'writeto', spy)
    out = PC._correct_at_middle(src)
    assert seen == [(out + '.part', set())] and set(glob.glob(folder + '/*')) - before == {os.path.join(folder, out)}


def _refused(PC, root, match):
    with pytest.raises(PC.BeamCorrectionRefused, match=match):
        PC.correct_hour_at_middle(root, ['55MHz'], logging.getLogger('t'), max_workers=2)


def test_step_refuses_a_failed_write(PC, tmp_path, monkeypatch):
    root = str(tmp_path)
    want = _hour(root, '55MHz')

    def disk_full(path, *a, **k):
        with open(path, 'wb') as f:
            f.write(b' ' * 3000)
        raise OSError(28, 'No space left on device')
    monkeypatch.setattr(fits, 'writeto', disk_full)       # the workers are forked: they inherit it
    _refused(PC, root, '4 of 4 images not corrected.*No space left')
    assert sorted(os.path.join(d, f) for d, _, n in os.walk(root) for f in n) == sorted(want)


def test_step_refuses_an_input_already_corrected(PC, tmp_path):
    root = str(tmp_path)
    _image(next(iter(_hour(root, '55MHz'))), 0, 3590.0, PBCORR=True)
    _refused(PC, root, '1 of 4 images not corrected.*no corrected image was written')


def test_step_refuses_a_dewarped_copy_of_an_earlier_beam(PC, tmp_path):
    root = str(tmp_path)
    _hour(root, '55MHz')
    _image(f'{root}/55MHz/I/deep/55MHz-I-Taper-3590s-R0.75-20241229_114918-image.pbcorr_dewarped.fits', 0, 3590.0, PBCORR=True)
    _refused(PC, root, '1 of 5 corrected images do not have the beam')


def test_check_beam_times(PC, tmp_path):
    root = str(tmp_path)
    p = f'{root}/55MHz/I/deep/55MHz-I-Taper-3590s-R0.75-20241229_114918-image.pbcorr_dewarped.fits'
    good = (T0 + TimeDelta(1795.0, format='sec')).isot
    _image(p, 0, 3590.0, PBCORR=True, PBTIME=good)
    assert PC.check_beam_times(root, ['55MHz']) == 1
    _image(p, 0, 3590.0, PBCORR=True, PBTIME=T0.isot)
    with pytest.raises(PC.BeamCorrectionRefused, match='1795 s from the middle'):
        PC.check_beam_times(root, ['55MHz'])
    _image(p, 0, 3590.0, PBCORR=True)
    with pytest.raises(PC.BeamCorrectionRefused, match='no PBTIME'):
        PC.check_beam_times(root, ['55MHz'])
    _image(p, 0, 3590.0, PBCORR=True, PBTIME=good)
    with pytest.raises(PC.BeamCorrectionRefused, match='41MHz: no beam-corrected image'):
        PC.check_beam_times(root, ['55MHz', '41MHz'])


@pytest.fixture
def PU(monkeypatch):
    """pipeline_utils with CASA, casacore and the source finder stubbed: the renaming step needs none of them."""
    import importlib
    tables, tasks = types.ModuleType('casacore.tables'), types.ModuleType('casatasks')
    tasks.casalog = tasks.concat = tasks.flagdata = None
    casacore = types.ModuleType('casacore')
    casacore.tables = tables
    for name, mod in (('casacore', casacore), ('casacore.tables', tables), ('casatasks', tasks), ('bdsf', types.ModuleType('bdsf'))):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.delitem(sys.modules, 'exopipe.phase2.pipeline_utils', raising=False)
    yield importlib.import_module('exopipe.phase2.pipeline_utils')
    sys.modules.pop('exopipe.phase2.pipeline_utils', None)


@pytest.mark.parametrize('n_out', [1, 6])
def test_phase1_takes_the_middle_that_its_renaming_step_wrote(PC, PU, tmp_path, monkeypatch, n_out):
    """The images as WSClean names them, renamed by Phase 1's own add_timestamps_to_images from the integration times (357
    sets of 10.031 s, five missing in the first ten minutes), then corrected as process_subband does: without a time."""
    dt = 10.031
    t = T0.mjd * 86400.0 + dt * np.array([i for i in range(362) if not 20 <= i < 25])

    class Table:
        def __init__(self, *a, **k):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def getcol(self, name):
            return {'TIME': np.repeat(t, 3), 'INTERVAL': np.full(3 * len(t), dt)}[name]
    monkeypatch.setattr(PU.pt, 'table', Table, raising=False)
    want = []
    for i in range(n_out):
        k0, k1 = i * len(t) // n_out, (i + 1) * len(t) // n_out
        start, end = t[k0] - T0.mjd * 86400.0, t[k1 - 1] + dt - T0.mjd * 86400.0
        want.append((start + end) / 2.0)
        _image(f'{tmp_path}/55MHz-I-X' + (f'-t{i:04d}' if n_out > 1 else '') + '-image.fits', start, 0, block=False)
    assert PU.add_timestamps_to_images(str(tmp_path), '55MHz-I-X', 'x.ms', n_out, logging.getLogger('t'))
    names = sorted(glob.glob(f'{tmp_path}/*.fits'))
    assert len(names) == n_out
    for p, middle in zip(names, want):
        PC.apply_pb_correction(p)
        out = PC._corrected_name(p)
        assert abs(_beam_seconds(out) - middle) < 1.05, (p, middle)                # names hold whole seconds
        assert abs((Time(fits.getheader(out)['PBTIME']) - T0).sec - middle) < 1.0 and 'PBTIME' not in fits.getheader(p)


@pytest.mark.parametrize('name', ['a-image.fits', 'a-image-20241229_114918-20241229_114919.fits', 'a-image-20241399_114918.fits'])
def test_phase1_refuses_a_name_without_one_middle_time(PC, tmp_path, name):
    p = _image(f'{tmp_path}/{name}', 700.0, 3590.0, block=False)
    with pytest.raises(PC.BeamCorrectionRefused, match='no middle time in the name'):
        PC.apply_pb_correction(p)
    assert os.listdir(tmp_path) == [name]


def test_controller_order_and_staging():
    src = open(os.path.join(os.path.dirname(exopipe.__file__), 'phase2', 'phase2_controller.py')).read()
    main = src[src.index('# -- STEP 2b'):src.index('# -- STEP 4: Flux Scale')]
    at = [main.index(s) for s in ('correct_interval_headers(work_dir', 'if args.skip_dewarp:', 'pb_correct.check_beam_times(work_dir',
                                  'else:\n        from exopipe.phase2 import v_leakage', 'v_leakage.correct_hour(work_dir',      # I to V leakage before the beam
                                  '\n        pb_correct.correct_hour_at_middle(work_dir', 'run_cascade_dewarping(\n')]
    assert at == sorted(at)
    copy = src[src.index('def copy_to_nvme('):src.index('# STEP 4: WIDEBAND PRODUCT FORMATION')]
    assert copy.index('if "pbcorr" in bn:\n                        continue') < copy.index('pairs.append(')
    assert 'no PB-corrected images' not in src      # a front end that writes none (the GPU engine) is not warned about


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
