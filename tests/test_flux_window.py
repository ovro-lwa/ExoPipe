"""Phase 2's flux-scale test of a subband (exopipe/phase2/flux_window.py): made on synthetic images and a synthetic archive.

1. the scale: the image's flux over the Master's in native units (the flux factor in the Master's pixels taken out)
2. the window of each band, too few sources, and what happens to a subband that cannot be tested
3. phase2_controller: a refused subband is excluded like one with a corrupt dirty image, and every subband is recorded
"""
import csv
import os
import sys

import numpy as np
import pytest
from astropy.io import fits

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]
from exopipe.common import exclusions as EX
from exopipe.phase2 import flux_window as FW
from exopipe.phase3.config import CFG
from exopipe.phase3.lib.hybrid.stack import StackRefusal

N, CDELT, BMAJ = 300, 0.1, 0.5                       # pixels, deg per pixel, beam in deg (5 pixels)
FACTOR = 0.8                                         # the flux factor in the pixels of the archived Master


def _sky(n_sources=12):
    """n_sources round sources of 20-90 Jy, a beam wide, within 12 deg of the image center, on 0.1 Jy noise"""
    y, x = np.indices((N, N))
    d = np.random.RandomState(1).normal(0, 0.1, (N, N))
    s = BMAJ / CDELT / 2.3548
    for k in range(n_sources):
        a = 2 * np.pi * k / n_sources
        d += (20 + 6 * k) * np.exp(-((x - 150 - 80 * np.cos(a)) ** 2 + (y - 150 - 80 * np.sin(a)) ** 2) / (2 * s * s))
    return d


def _header(ra=82.0, dec=37.0):
    """the center at the zenith of OVRO at the image's time (LST 05h30m)"""
    h = fits.Header()
    for i, (t, v, c) in enumerate((('RA---SIN', ra, -CDELT), ('DEC--SIN', dec, CDELT)), 1):
        h[f'CTYPE{i}'], h[f'CRVAL{i}'], h[f'CDELT{i}'], h[f'CRPIX{i}'], h[f'CUNIT{i}'] = t, v, c, 151.0, 'deg'
    h['DATE-OBS'], h['BMAJ'], h['BMIN'] = '2025-11-01T10:39:00', BMAJ, BMAJ
    return h


def _master(root, sb='50MHz', lst='05h', data=None, factor=FACTOR, name=None):
    d = root / lst / sb
    d.mkdir(parents=True, exist_ok=True)
    name = name or f'{sb}_I_deep_Taper_Robust-0.75_shflux_mdewarp_dewarped_aligned_coadd_LST{lst}_20241227-20251014_N015.fits'
    h = _header()
    h['PRODNAME'] = name
    if factor:
        h['SHSCALE'] = factor
    fits.writeto(str(d / name), (_sky() if data is None else data) * (factor or 1), h)
    return str(d / name)


def _phase1(root, sb='50MHz', scale=1.0, data=None, own_run=False, image=True, **header):
    d = root / sb
    (d / 'I' / 'deep').mkdir(parents=True)
    h = _header(**header)
    if image:
        for name, k in (('', 1.0), ('.pbcorr', 50.0)):          # the beam-corrected copy is never the one measured
            fits.writeto(str(d / 'I' / 'deep' / f'{sb}-I-Deep-Taper-Robust-0.75-image-20251101_103900{name}.fits'),
                         k * scale * (_sky() if data is None else data), h)
        fits.writeto(str(d / 'I' / 'deep' / f'{sb}-I-Deep-NoTaper-Robust-0.75-image-20251101_103900.fits'), 50 * _sky(), h)
    if own_run:
        (d / EX.ATTEMPT_RECORD).write_text('{"attempt_id": "A"}')
    return str(d)


@pytest.fixture
def archive(tmp_path, monkeypatch):
    a = tmp_path / 'archive'
    a.mkdir()
    monkeypatch.setattr(CFG.hybrid, 'ARCHIVE_MASTERS', str(a))
    return a


# 1. the scale ---------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('scale', [0.05, 0.72, 1.0, 1.5])
def test_the_scale_is_the_flux_over_the_masters_native_flux(tmp_path, archive, scale):
    m = _master(archive)
    d = _phase1(tmp_path / 'run', scale=scale)
    got, n = FW.flux_scale(f'{d}/I/deep/50MHz-I-Deep-Taper-Robust-0.75-image-20251101_103900.fits', m)
    assert got == pytest.approx(scale, rel=0.01) and n == 12, (got, n)


def test_what_phase_3s_function_is_given(tmp_path, archive, monkeypatch):
    """as in Phase 3: pixels blank in the Master or in the image are masked and hold 0; the MASTER's beam, not the image's; the
    image's own time; the default reading (its maximum near each peak)"""
    from exopipe.phase3.lib.masters import coadd
    ref, img = _sky(), 0.72 * _sky()
    ref[:, 280:], img[:20], img[40, 40] = np.nan, np.nan, 0.0
    m = _master(archive, data=ref)
    d = _phase1(tmp_path / 'run', data=img)
    path = f'{d}/I/deep/50MHz-I-Deep-Taper-Robust-0.75-image-20251101_103900.fits'
    with fits.open(path, mode='update', memmap=False) as h:
        h[0].header['BMAJ'], h[0].header['DATE-OBS'] = 0.9, '2025-11-01T10:39:07'
    given = []
    monkeypatch.setattr(coadd, 'measure_flux_scale', lambda *a, **k: (given.append((a, k)), (None, np.array([0.72, 0, 0]), 12))[1])
    assert FW.flux_scale(path, m) == (0.72, 12)
    (data, native, wcs, beam_pix, blank, when), more = given[0]
    want = np.isnan(ref) | np.isnan(img) | (img == 0)
    assert np.array_equal(blank, want) and want.sum() > 0 and more == {}, more
    assert np.array_equal(data, np.nan_to_num(img)) and np.allclose(native, np.nan_to_num(ref), rtol=1e-12)
    assert beam_pix == pytest.approx(BMAJ / CDELT) and when.isot == '2025-11-01T10:39:07.000', (beam_pix, when.isot)
    assert wcs.wcs.crval[0] == 82.0


def test_a_master_without_its_flux_factor_is_an_error(tmp_path, archive):
    m = _master(archive, factor=None)
    d = _phase1(tmp_path / 'run')
    with pytest.raises(RuntimeError, match='carries no flux scale'):
        FW.flux_scale(f'{d}/I/deep/50MHz-I-Deep-Taper-Robust-0.75-image-20251101_103900.fits', m)


# 2. the verdict -------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('sb,scale,refused', [
    ('18MHz', 0.33, True), ('18MHz', 0.38, False), ('23MHz', 0.52, True), ('23MHz', 0.58, False), ('27MHz', 0.52, True),
    ('27MHz', 0.58, False), ('32MHz', 0.66, True), ('32MHz', 0.74, False), ('82MHz', 0.66, True), ('82MHz', 0.74, False),
    ('18MHz', 1.5, False), ('18MHz', 1.7, True), ('82MHz', 1.5, False), ('82MHz', 1.7, True)])
def test_the_window_of_each_band(tmp_path, archive, sb, scale, refused):
    m = _master(archive, sb)
    d, rows = _phase1(tmp_path / 'run', sb, scale), {}
    out = FW.refused_subbands('05h', {sb: d}, rows)
    assert sorted(out) == ([sb] if refused else []), (out, rows)
    if refused:
        assert out[sb].startswith('flux-scale test: ') and ' of the flux of the Master is outside ' in out[sb], out
        assert ',' not in out[sb], 'the reason is written into a CSV record as it is'
    row = dict(zip(FW.FIELDS, rows[sb]))
    assert row['verdict'] == ('outside' if refused else 'inside') and row['sources'] == 12 and row['master'] == m, row
    assert float(row['scale']) == pytest.approx(scale, rel=0.02) and row['image'].startswith(d) and 'pbcorr' not in row['image']


def test_a_scale_that_cannot_be_measured_is_refused(tmp_path, archive):
    """4 usable sources: measure_flux_scale returns 1.0 there, which is no measurement; and a blank image"""
    few = _sky(4)
    _master(archive, data=few)
    _master(archive, '55MHz')
    dirs = {'50MHz': _phase1(tmp_path / 'run', data=few), '55MHz': _phase1(tmp_path / 'run', '55MHz', data=np.zeros((N, N)))}
    rows = {}
    out = FW.refused_subbands('05h', dirs, rows)
    assert out == {'50MHz': 'flux-scale test: not measurable (4 usable sources; 5 needed)',
                   '55MHz': 'flux-scale test: not measurable (0 usable sources; 5 needed)'}, out
    assert {r[1] for r in rows.values()} == {'too few sources'}, rows


@pytest.mark.parametrize('own_run', [False, True])
def test_a_subband_that_cannot_be_tested(tmp_path, archive, own_run):
    """no image, or one on another grid: refused in a run of v2's own Phase 1, used and recorded in the archive. No Master
    (13 MHz): always used and recorded, or the band would be dropped on every night"""
    for sb in ('50MHz', '55MHz', '59MHz'):
        _master(archive, sb)
    run = tmp_path / 'run'
    dirs = {'50MHz': _phase1(run, '50MHz', image=False, own_run=own_run), '55MHz': _phase1(run, '55MHz', own_run=own_run, ra=81.0),
            '59MHz': _phase1(run, '59MHz', own_run=own_run, data=np.ones((N - 2, N - 2))),
            '13MHz': _phase1(run, '13MHz', own_run=own_run)}
    rows = {}
    out = FW.refused_subbands('05h', dirs, rows)
    assert {sb: r[1] for sb, r in rows.items()} == {
        '50MHz': 'not tested: ' + FW.NO_IMAGE, '55MHz': 'not tested: ' + FW.OTHER_GRID, '59MHz': 'not tested: ' + FW.OTHER_GRID,
        '13MHz': 'not tested: ' + FW.NO_MASTER}, rows
    assert out == ({'50MHz': 'flux-scale test: ' + FW.NO_IMAGE, '55MHz': 'flux-scale test: ' + FW.OTHER_GRID,
                    '59MHz': 'flux-scale test: ' + FW.OTHER_GRID} if own_run else {}), out


def test_a_beam_corrected_copy_alone_is_no_image(tmp_path, archive):
    _master(archive)
    d, rows = _phase1(tmp_path / 'run', own_run=True), {}
    os.remove(f'{d}/I/deep/50MHz-I-Deep-Taper-Robust-0.75-image-20251101_103900.fits')
    assert FW.refused_subbands('05h', {'50MHz': d}, rows) == {'50MHz': 'flux-scale test: ' + FW.NO_IMAGE}, rows


def test_an_archive_that_cannot_be_read_is_not_a_missing_master(tmp_path, archive, monkeypatch):
    d = _phase1(tmp_path / 'run')
    monkeypatch.setattr(CFG.hybrid, 'ARCHIVE_MASTERS', str(tmp_path / 'not mounted'))
    with pytest.raises(OSError):
        FW.refused_subbands('05h', {'50MHz': d})


def test_a_cell_with_two_masters_is_an_error(tmp_path, archive):
    d = _phase1(tmp_path / 'run')
    _master(archive)
    _master(archive, name='50MHz_I_deep_Taper_Robust-0.75_shflux_mdewarp_dewarped_aligned_coadd_LST05h_20241227-20251101_N016.fits')
    with pytest.raises(StackRefusal, match='2 archived masters'):
        FW.refused_subbands('05h', {'50MHz': d})


# 3. the controller ------------------------------------------------------------------------------------------------------------
def test_the_controller_excludes_the_subband_and_records_every_test(tmp_path, monkeypatch):
    """46 MHz outside the window: excluded with its reason, Green and Full not formed. 41 MHz without a Master is used, and the
    log says so. 73 MHz, excluded by data_decisions, is not tested."""
    from test_subband_refusal_record import _run_phase2, _sb_dir
    asked = []

    def test(lst, dirs, rows=None):
        asked.append((lst, sorted(dirs)))
        for sb in dirs:
            rows[sb] = (sb, {'46MHz': 'outside', '41MHz': 'not tested: ' + FW.NO_MASTER}.get(sb, 'inside'), '0.05', 12, 0.7, 1.6, 'i', 'm')
        return {'46MHz': 'flux-scale test: 0.050 of the flux of the Master is outside 0.7-1.6'} if '46MHz' in dirs else {}
    status, log, work = _run_phase2(monkeypatch, tmp_path, lambda sb, p: _sb_dir(sb, p, 1000), dd=('73MHz',), flux=test)
    assert isinstance(status, dict) and '46MHz' not in status and '73MHz' not in status and '41MHz' in status, (status, log)
    assert len(asked) == 1 and asked[0][0] == '05h' and '73MHz' not in asked[0][1] and '46MHz' in asked[0][1], asked
    with open(os.path.join(work, 'excluded_subbands.csv'), newline='') as fh:
        out = {r['subband']: r['reason'] for r in csv.DictReader(fh)}
    assert out == {'46MHz': 'flux-scale test: 0.050 of the flux of the Master is outside 0.7-1.6', '73MHz': 'data_decisions exclude'}
    with open(os.path.join(work, 'flux_scale_test.csv'), newline='') as fh:
        rows = list(csv.DictReader(fh))
    assert [r['subband'] for r in rows] == sorted(asked[0][1], key=lambda x: int(x[:-3])), rows
    assert {r['subband']: r['verdict'] for r in rows if r['verdict'] != 'inside'} == {
        '46MHz': 'outside', '41MHz': 'not tested: ' + FW.NO_MASTER}, rows
    assert log.count('used WITHOUT the flux-scale test') == 1 and 'Subband 41MHz used WITHOUT the flux-scale test' in log, log
    assert "'Green'" in log.split('Wideband bands NOT FORMED (excluded constituent): ')[1].split('\n')[0], log


def test_a_subband_that_appears_during_the_wait_is_tested(tmp_path, monkeypatch):
    from test_subband_refusal_record import _run_phase2, _sb_dir

    def test(lst, dirs, rows=None):
        for sb in dirs:
            rows[sb] = (sb, 'outside' if sb == '50MHz' else 'inside', '0.05', 12, 0.7, 1.6, 'i', 'm')
        return {'50MHz': 'flux-scale test: refused'} if '50MHz' in dirs else {}
    status, log, work = _run_phase2(monkeypatch, tmp_path, lambda sb, p: _sb_dir(sb, p, 1000),
                                    late=('50MHz', lambda sb, p: _sb_dir(sb, p, 1000)), flux=test)
    assert isinstance(status, dict) and '50MHz' not in status and '46MHz' in status, (status, log)
    assert 'Subband 50MHz excluded at the discovery after the wait: flux-scale test: refused' in log, log
    with open(os.path.join(work, 'flux_scale_test.csv'), newline='') as fh:
        assert len(list(csv.DictReader(fh))) == 15


if __name__ == '__main__':
    sys.exit(pytest.main([__file__, '-q', '-p', 'no:cacheprovider']))
