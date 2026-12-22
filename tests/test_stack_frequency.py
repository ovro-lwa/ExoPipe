"""lib/search/stack_frequency: the night's own frequency of a sub-LST 10-minute stack built before 2026-12-11, read the
stack chain's way (subband: its archived 10-s frames named in the flow cube's FRAME_TABLE; wideband: WBFREQ + the
weighted member offsets). Synthetic cubes and frames under tmp_path; nothing on Lustre is read."""
import os

import numpy as np
import pytest
from astropy.io import fits

from exopipe.common import phase2_config as pcfg
from exopipe.phase3.core import products as pp
from exopipe.phase3.lib.search import stack_frequency as SF

LST, DATE = '13h', '2025-04-05'


def _c(sb):
    return float(pcfg.SUBBAND_FREQ_HZ[sb]['center'])


@pytest.fixture
def sky(tmp_path, monkeypatch):
    """Cube root and frame root under tmp_path; no pinned run unless a test sets one."""
    cubes, frames = tmp_path / 'cubes', tmp_path / 'frames'
    monkeypatch.setattr(SF, '_cube_path',
                        lambda lst, date, sb, S: str(cubes / f'{lst}_{date}' / f'{lst}_{date}_{sb}_{S}_flowcube.fits'))
    from exopipe.phase3.core import inputs
    monkeypatch.setattr(inputs, 'frame_root', lambda lst, date: str(frames))
    pin = {'run': None}
    monkeypatch.setattr(inputs, 'phase1_run_pin', lambda lst, date, path=None: pin['run'])
    SF._CACHE.clear()
    yield {'cubes': cubes, 'frames': frames, 'pin': pin}
    SF._CACHE.clear()


def _frame_header(freq, dateobs):
    h = fits.Header()
    h['NAXIS'] = 3
    h['CTYPE3'], h['CRVAL3'], h['CUNIT3'] = 'FREQ', freq, 'Hz'
    h['DATE-OBS'] = dateobs
    return h


def _write_frame(sky, sb, run, name, freq, dateobs, sub='snapshots'):
    d = sky['frames'] / LST / DATE / run / sb / sub
    d.mkdir(parents=True, exist_ok=True)
    fits.PrimaryHDU(header=_frame_header(freq, dateobs)).writeto(str(d / (name + '.fz')))


def _write_cube(sky, sb, S, n, blank=(), p1run='Run_A', prefix=''):
    """A flow cube with n FRAME_TABLE rows: source_file names, the frame header (DATE-OBS per row), blank flags."""
    p = SF._cube_path(LST, DATE, sb, S)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    names = [f'{prefix}{sb}-Snapshot-{i:04d}-image.fits' for i in range(n)]
    hdrs = [_frame_header(_c(sb), f'2025-04-05T08:{i // 6:02d}:{(i % 6) * 10:02d}').tostring(sep='\n')
            for i in range(n)]
    cols = fits.ColDefs([fits.Column(name='source_file', format='64A', array=np.array(names)),
                         fits.Column(name='header', format=f'{max(len(x) for x in hdrs)}A', array=np.array(hdrs)),
                         fits.Column(name='blank', format='L', array=np.array([i in blank for i in range(n)]))])
    prim = fits.PrimaryHDU()
    if p1run:
        prim.header['P1RUN'] = p1run
    tab = fits.BinTableHDU.from_columns(cols, name='FRAME_TABLE')
    fits.HDUList([prim, tab]).writeto(p)
    return names, hdrs


def test_sample_rows_every_60th_non_blank_and_the_last():
    blank = [i < 5 for i in range(130)]
    assert SF.sample_rows(blank) == [5, 65, 125, 129]
    assert SF.sample_rows([True] * 3) == []
    assert SF.sample_rows([False]) == [0]


def test_subband_reads_only_the_sampled_frames(sky):
    names, _ = _write_cube(sky, '32MHz', 'I', 130, blank=range(5))
    f0 = _c('32MHz') + 12345.6
    for i in (5, 65, 125, 129):                                   # only the sampled frames exist: no other is read
        _write_frame(sky, '32MHz', 'Run_A', names[i], f0, 'x')
    got = SF.night_subband_frequency(LST, DATE, '32MHz', 'I')
    assert (got['RESTFRQ'], got['CRVAL3'], got['FREQSRC'], got['n_read']) == (f0, f0, names[5] + '.fz', 4)
    f = SF.stack_frequency(LST, DATE, '32MHz', 'I', fits.Header(), 'x')
    assert f == {'RESTFRQ': f0, 'CRVAL3': f0, 'FREQSRC': names[5] + '.fz'}


@pytest.mark.parametrize('case, match', [
    ('disagree', 'disagree'), ('missing_frame', 'found in 0 runs'), ('out_of_band', "not inside 32MHz's band"),
    ('no_cube', 'no flow cube'), ('all_blank', 'no non-blank frame')])
def test_subband_refusals(sky, case, match):
    if case != 'no_cube':
        names, _ = _write_cube(sky, '32MHz', 'V', 61, blank=range(61) if case == 'all_blank' else ())
        f0 = _c('32MHz')
        for i in (0, 60):
            if case == 'missing_frame' and i == 60:
                continue
            v = f0 + (1.0 if case == 'disagree' and i == 60 else 0.0)
            _write_frame(sky, '32MHz', 'Run_A', names[i], 20.0e6 if case == 'out_of_band' else v, 'x')
    with pytest.raises(pp.OwnFrequencyRefused, match=match):
        SF.night_subband_frequency(LST, DATE, '32MHz', 'V')


def test_frame_in_two_runs_pinned_run_else_the_recorded_header(sky):
    names, hdrs = _write_cube(sky, '27MHz', 'I', 1, p1run='')     # no P1RUN: every Run_* of the night
    f_a, f_b = _c('27MHz') + 1000.0, _c('27MHz') - 1000.0
    rec = fits.Header.fromstring(hdrs[0], sep='\n')
    _write_frame(sky, '27MHz', 'Run_A', names[0], f_a, 'another integration')
    _write_frame(sky, '27MHz', 'Run_B', names[0], f_b, rec['DATE-OBS'], sub='snapshots_clean')
    assert SF.night_subband_frequency(LST, DATE, '27MHz', 'I')['RESTFRQ'] == f_b     # the frame carrying the record
    SF._CACHE.clear()
    sky['pin']['run'] = 'Run_A'
    assert SF.night_subband_frequency(LST, DATE, '27MHz', 'I')['RESTFRQ'] == f_a     # the pinned run
    SF._CACHE.clear()
    sky['pin']['run'] = None
    _write_frame(sky, '27MHz', 'Run_C', names[0], f_a, rec['DATE-OBS'])
    with pytest.raises(pp.OwnFrequencyRefused, match='found in 2 runs'):
        SF.night_subband_frequency(LST, DATE, '27MHz', 'I')


def _wideband(sky, offsets, W):
    """Members of Red with own frequency c + offset (I and V); a window header as the pre-2026-12-11 chain wrote it."""
    bands = ['23MHz', '27MHz', '32MHz', '36MHz']
    for b, d in zip(bands, offsets):
        for S in ('I', 'V'):                                      # both cubes name the one frame of the integration
            names, _ = _write_cube(sky, b, S, 1)
        _write_frame(sky, b, 'Run_A', names[0], _c(b) + d, 'x')
    W = np.asarray(W, float)
    hs = fits.Header()
    hs['WBMEMB'] = ','.join(bands)
    hs['WBWGTS'] = ','.join('%.4g' % x for x in W / W.sum())
    hs['WBFREQ'] = float(np.sum(W * np.array([_c(b) for b in bands])) / W.sum())
    hs['LSTWIN'] = 0                                              # a first window: 0 is a window
    exact = float(np.sum(W * np.array([_c(b) + d for b, d in zip(bands, offsets)])) / W.sum())
    return hs, exact


def test_wideband_is_wbfreq_plus_the_weighted_member_offsets(sky):
    W = np.array([0.0404537, 0.1256049, 0.3885951, 0.4453463])
    d = np.array([-5000.0, 2500.0, -11250.0, 7000.0])
    hs, exact = _wideband(sky, list(d), W)
    got = SF.stack_frequency(LST, DATE, 'Red', 'V', hs, 'x')
    w = np.array([float(x) for x in hs['WBWGTS'].split(',')])
    bound = float(np.abs(W / W.sum() - w / w.sum()).sum() * np.abs(d - d.mean()).max())   # the restamp's bound
    assert bound < 2.0 and abs(got['RESTFRQ'] - exact) <= bound and abs(got['CRVAL3'] - exact) <= bound, (got, exact)
    assert got['FREQSRC'] == 'sublst_13h_2025-04-05_Red_V_w0.fits'
    # the plain mean with the 4-digit weights: far off
    naive = float(np.sum(w * np.array([got_m['RESTFRQ'] for got_m in (
        SF.night_subband_frequency(LST, DATE, b, 'I') for b in hs['WBMEMB'].split(','))])) / w.sum())
    assert abs(naive - exact) > 10.0, naive - exact


@pytest.mark.parametrize('case, match', [
    ('wbfreq', 'is not the WBWGTS-weighted mean'), ('weights', 'do not pair'), ('lstwin', 'without LSTWIN'),
    ('iv', 'I and V own frequencies disagree')])
def test_wideband_refusals(sky, case, match):
    hs, _ = _wideband(sky, [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])
    if case == 'wbfreq':
        hs['WBFREQ'] = hs['WBFREQ'] + 5.0e5
    elif case == 'weights':
        hs['WBWGTS'] = '0.5,0.5'
    elif case == 'lstwin':
        del hs['LSTWIN']
    else:                                                         # member 27MHz: its V cube names another frame
        os.remove(SF._cube_path(LST, DATE, '27MHz', 'V'))
        names, _ = _write_cube(sky, '27MHz', 'V', 1, prefix='V-')
        _write_frame(sky, '27MHz', 'Run_A', names[0], _c('27MHz') + 3.0, 'x')
    with pytest.raises(pp.OwnFrequencyRefused, match=match):
        SF.stack_frequency(LST, DATE, 'Red', 'I', hs, 'x')
