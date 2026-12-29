"""13 MHz in v2: imaged and measured, in no wideband product and in no search (exopipe/common/imaged_subbands.py; Gregg 2026-12-27).

1. The lists: 13 MHz is not among the 15 of phase2_config.ALL_SUBBANDS and belongs to no band.
2. Red, Green, Blue and Full of both phases are stacked from the same images whether the run holds 13 MHz images or not, and a
   refused 13 MHz blocks none of them.
3. 13 MHz is dewarped after the cascade, on 18 MHz; the cascade itself is not touched, and a failure of 13 MHz stops nothing.
4. Phase 2 takes 13 MHz only when asked (--imaged_only), never searches it, never waits for it, and measures the targets on its
   images also when the other subbands are left to Phase 3 (--skip_photometry), which cannot measure a subband without a Master.
5. The front end: a new hour on the GPU route has 13 MHz as a 16th subband, one on the CPU route has not; an hour whose 13 MHz is
   refused goes on; an hour with nothing but 13 MHz is refused, not an error.
6. The raw data of 13 MHz join an hour's retention record only when its images were made and Phase 2 took them.
Data-free."""
import json
import os
import shutil
import sys
import types

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import test_subband_refusal_record as RR                                                             # noqa: E402
import test_wideband_every_member as WB                                                              # noqa: E402
from exopipe.common import exclusions as EX, phase2_config                                           # noqa: E402
from exopipe.common.imaged_subbands import IMAGED_ONLY, IMAGED_SUBBANDS                              # noqa: E402
from test_drive_front import DATE, E, SBS, Front, _arg, _pre                                         # noqa: E402
from test_drive_front_gpu import Gpu                                                                 # noqa: E402

SB = '13MHz'
BANDS = ('Red', 'Green', 'Blue', 'Full')


def test_the_lists():
    from exopipe.phase3.config import CFG
    assert IMAGED_ONLY == (SB,) and IMAGED_SUBBANDS == (SB,) + tuple(phase2_config.ALL_SUBBANDS) and len(IMAGED_SUBBANDS) == 16
    assert SB not in phase2_config.ALL_SUBBANDS and SB not in CFG.instrument.ALL_SUBBANDS
    assert SB not in phase2_config.SUBBAND_TO_BAND and all(SB not in EX.wideband_members(b) for b in BANDS)
    assert EX.wideband_bands_not_formed({SB}) == set()


def test_the_plan_of_an_hour_has_13mhz_unless_other_subbands_are_named(monkeypatch, tmp_path):
    from exopipe.phase1 import night_plan as NP
    got = []
    monkeypatch.setattr(NP, 'plan_hour', lambda lst, date, label, subbands, *a: got.append(subbands) or {'subbands': {}})
    args = ['--date', '2026-01-03', '--lst', '07h', '--run_label', 'x', '--cal_record', 'r', '--xy_table', 'x', '--out', str(tmp_path)]
    NP.main(args), NP.main(args + ['--subbands', '18MHz'])
    assert got == [list(IMAGED_SUBBANDS), ['18MHz']]


def test_the_headers_of_13mhz_are_corrected_and_audited(tmp_path):
    """The same files as 13 and as 18 MHz: the same corrections (times, V beam, frequency, names), each with its own frequency"""
    import logging
    import numpy as np
    from astropy.io import fits
    from exopipe.common import validate_fits_headers as V
    lists = {}
    for sb in (SB, '18MHz'):
        for pol, name in (('I', '{sb}-I-Deep-Taper-Robust-0.75-image-20261226_050416.fits'), ('V', '{sb}-V-Taper-Deep-image-20261226_050416.fits')):
            h = fits.PrimaryHDU(np.ones((8, 8), 'f4'))
            h.header['DATE-OBS'] = '2026-12-26T04:34:20.0'
            if pol == 'I':
                h.header['BMAJ'], h.header['BMIN'], h.header['BPA'] = 0.4, 0.3, 10.0
            path = str(tmp_path / 'run' / sb / pol / 'deep' / name.format(sb=sb))
            os.makedirs(os.path.dirname(path))
            h.writeto(path)
    audit = V.audit_phase1('03h', '2026-12-26', run_dir=str(tmp_path / 'run'))
    assert len(audit['reports']) == 4
    V.correct_interval_headers(str(tmp_path / 'run'), logging.getLogger('t'))
    for sb in (SB, '18MHz'):
        for pol in 'IV':
            d = str(tmp_path / 'run' / sb / pol / 'deep')
            name, = os.listdir(d)
            lists.setdefault(sb, []).append(name.replace(sb, 'sb'))
            h, f = fits.getheader(os.path.join(d, name)), phase2_config.SUBBAND_FREQ_HZ[sb]
            assert (h['RESTFRQ'], h['FREQ_MIN'], h['FREQ_MAX'], h['CRVAL3'], h['BMAJ']) == (f['center'], f['lo'], f['hi'], f['center'], 0.4), name
            assert 'DURATION' in h and 'DATE-END' in h, name
    assert lists[SB] == lists['18MHz'] and not any('Deep' in n for n in lists[SB]), lists                      # the standard names


# 2. the wideband products ---------------------------------------------------------------------------------------------------
def _p1_13(run_dir):
    for pat in WB.P1_FILES:
        WB._touch(os.path.join(run_dir, SB, pat.format(sb=SB)))


@pytest.mark.parametrize('state', ['images', 'refused'])
def test_phase1_stacks_the_same_images_with_and_without_13mhz(tmp_path, monkeypatch, state):
    want = WB._p1_stack(monkeypatch, WB._p1_run_dir(tmp_path / 'a'))[1:]
    run = WB._p1_run_dir(tmp_path / 'b')
    if state == 'images':
        _p1_13(run)
    else:
        os.makedirs(os.path.join(run, SB))
        with open(os.path.join(run, SB, EX.REFUSAL_RECORD), 'w') as f:
            json.dump({'step': 'setup', 'reason': 'fake', 'kind': 'gate'}, f)
    got = WB._p1_stack(monkeypatch, run)[1:]
    strip = lambda s, root: {k: [os.path.relpath(p, root) for p in v] for k, v in s.items()}         # noqa: E731
    assert strip(got[0], run) == strip(want[0], run.replace(str(tmp_path / 'b'), str(tmp_path / 'a'))) and len(got[0]) == 3 * len(WB.P1_BAND)
    assert got[1] == want[1] == []


def test_phase2_stacks_the_same_images_with_and_without_13mhz(tmp_path, monkeypatch):
    seen = {}
    want = WB._p2_stack(monkeypatch, WB._p2_run_dir(tmp_path / 'a'))
    run = WB._p2_run_dir(tmp_path / 'b')
    for rel in WB._p2_files(SB):
        WB._touch(os.path.join(run, SB, rel))
    got = WB._p2_stack(monkeypatch, run, seen=seen)
    a, b = str(tmp_path / 'a'), str(tmp_path / 'b')
    assert {k: [p.replace(b, a) for p in v] for k, v in got[0].items()} == want[0] and len(got[0]) == 3 * WB.P2_PER_BAND
    assert got[1:] == want[1:] and len(got[1]) == WB.P2_PER_BAND and got[2] == []
    assert SB not in repr(seen['tasks']) and SB not in repr(seen['history'])


# 3. the dewarping -----------------------------------------------------------------------------------------------------------
def _dewarp(monkeypatch, results, kept=True, broken=False, ok=True, method='rbf'):
    """phase2_controller.dewarp_imaged_only on a cascade's results, the cascade's functions standing in with their real
    parameters. Returns (the results, the calls)"""
    import inspect
    from exopipe.phase2 import cascade_dewarp as CD, phase2_controller as PC
    monkeypatch.undo()                                                                                  # the real functions
    calls, real = [], {n: inspect.signature(getattr(CD, n)) for n in ('_run_cascade_arm', 'dewarp_10min_intervals')}

    def arm(*a, **k):
        b = real['_run_cascade_arm'].bind(*a, **k).arguments
        calls.append(('hour', b['subband_list'], b['start_catalog'], b['start_subband'], b['method'], b['rbf_smoothing']))
        if broken:
            raise OSError('fake')
        b['results'].update({sb: ok for sb in b['subband_list']})

    def tenmin(*a, **k):
        b = real['dewarp_10min_intervals'].bind(*a, **k).arguments
        calls.append(('10min', b['subband_list'], b['method'], b['rbf_smoothing']))
    monkeypatch.setattr(CD, 'find_deep_pb_image_dewarped', lambda wd, sb, lg: f'{wd}/{sb}')
    monkeypatch.setattr(CD, '_recall_catalog', lambda image: f'kept {image}' if kept else None)
    monkeypatch.setattr(CD, 'extract_sources', lambda image, lg: f'extracted {image}')
    monkeypatch.setattr(CD, '_run_cascade_arm', arm)
    monkeypatch.setattr(CD, 'dewarp_10min_intervals', tenmin)
    args = types.SimpleNamespace(cascade_method=method, rbf_kernel='multiquadric', rbf_smoothing=1.5, rbf_epsilon=None,
                                 rbf_snr_weighting=False)
    PC.dewarp_imaged_only('/run', [SB], results, args, PC.logger)
    return results, calls


def test_13mhz_is_dewarped_on_the_lowest_of_the_others(monkeypatch):
    for kept in (True, False):
        got = _dewarp(monkeypatch, {'73MHz': True, '23MHz': True, '18MHz': True}, kept)
        assert got == ({'73MHz': True, '23MHz': True, '18MHz': True, SB: True},
                       [('hour', [SB], f'{"kept" if kept else "extracted"} /run/18MHz', '18MHz', 'rbf', 1.5), ('10min', [SB], 'rbf', 1.5)])
    results, calls = _dewarp(monkeypatch, {'73MHz': True, '23MHz': True, '18MHz': False})                   # 18 MHz failed
    assert calls[0][3] == '23MHz' and results == {'73MHz': True, '23MHz': True, '18MHz': False, SB: True}


def test_a_13mhz_that_is_not_dewarped_stops_nothing(monkeypatch):
    others = {'73MHz': True, '18MHz': True}
    results, calls = _dewarp(monkeypatch, dict(others), ok=False)
    assert results == dict(others, **{SB: False}) and [c[0] for c in calls] == ['hour']                      # no 10-minute images
    assert _dewarp(monkeypatch, dict(others), broken=True)[0] == others
    assert _dewarp(monkeypatch, dict(others), method='flow') == (others, []) and _dewarp(monkeypatch, {'73MHz': False})[1] == []


def test_the_controller_dewarps_13mhz_after_the_cascade(monkeypatch, tmp_path):
    from exopipe.phase2 import cascade_dewarp as CD, phase2_controller as PC
    got = []
    monkeypatch.setattr(CD, 'run_cascade_dewarping', lambda wd, lg, **k: got.append('cascade') or {'73MHz': True})
    monkeypatch.setattr(PC, 'dewarp_imaged_only', lambda wd, sbs, results, args, lg: got.append((sbs, results)))
    for hour, argv in (('a', ['--imaged_only', SB]), ('b', [])):
        _with_13(tmp_path / hour)
        RR._run_phase2(monkeypatch, tmp_path / hour, _good, formation='cascade', argv=argv)
    assert got == ['cascade', ([SB], {'73MHz': True}), 'cascade'], got


@pytest.mark.parametrize('refused', [SB, '73MHz'])
def test_a_13mhz_that_is_not_resampled_stops_nothing(monkeypatch, tmp_path, refused):
    """The spline step refuses a subband: 13 MHz leaves an error line and the hour goes on; any other subband stops the hour."""
    from exopipe.phase2 import cascade_dewarp as CD, hourly_resample as HR, phase2_controller as PC
    calls = []

    def resample(wd, sbs, lg, max_workers=8):
        calls.append(list(sbs))
        if refused in sbs:
            raise HR.ResampleRefused('fake refusal')
    monkeypatch.setattr(HR, 'resample_hour', resample)
    monkeypatch.setattr(CD, 'run_cascade_dewarping', lambda wd, lg, **k: {'73MHz': True})
    monkeypatch.setattr(PC, 'dewarp_imaged_only', lambda *a: None)
    _with_13(tmp_path)
    run = lambda: RR._run_phase2(monkeypatch, tmp_path, _good, formation='cascade', argv=['--imaged_only', SB])
    if refused != SB:
        with pytest.raises(HR.ResampleRefused):
            run()
        return
    status, log, _ = run()
    assert '13MHz: hour images not all resampled with the spline: fake refusal' in log, log[-800:]
    assert status == set() and calls[-1] == [SB] and SB not in calls[0] and len(calls[0]) == 15, (status, calls)      # up to the wideband formation


# 4. phase2_controller.main --------------------------------------------------------------------------------------------------
def _good(sb, sb_dir):
    RR._sb_dir(sb, sb_dir, 1000)


def _with_13(tmp_path, make=_good):
    make(SB, str(tmp_path / 'phase1' / '05h' / '2025-11-01' / 'Run_20251101_120000' / SB))


@pytest.mark.parametrize('there,asked', [(True, True), (True, False), (False, True)])
def test_phase2_takes_13mhz_only_when_asked_and_never_waits_for_it(monkeypatch, tmp_path, there, asked):
    if there:
        _with_13(tmp_path)
    status, log, _ = RR._run_phase2(monkeypatch, tmp_path, _good, argv=['--imaged_only', SB] if asked else [])
    want = set(phase2_config.ALL_SUBBANDS) | ({SB} if there and asked else set())
    assert set(status) == want and len(want) in (15, 16), log[-800:]
    assert ('13MHz is not in this run (not present); the other subbands go on without it' in log) == (asked and not there), log[-800:]


def test_a_refused_13mhz_blocks_no_band(monkeypatch, tmp_path):
    _with_13(tmp_path, lambda sb, p: RR._refused(p, 1000))
    status, log, wd = RR._run_phase2(monkeypatch, tmp_path, _good, formation=True, argv=['--imaged_only', SB])
    assert status == set(), (status, log[-800:])                                      # the bands main told the formation to skip
    assert '13MHz is not in this run (' in log and 'the other subbands go on without it' in log


def test_13mhz_is_measured_and_never_searched(monkeypatch, tmp_path):
    from exopipe.phase2 import phase2_controller as PC
    got = {}
    _with_13(tmp_path)

    def search(wd, subbands, *a, **k):
        got['searched'] = list(subbands)
        raise RR._StopAtImaging('searches')
    monkeypatch.setattr(PC, 'run_all_transient_searches', search)
    real = RR._run_phase2(monkeypatch, tmp_path, _good, formation=True,
                          argv=['--imaged_only', SB, '--skip_wideband', '--skip_photometry'])
    assert sorted(got['searched']) == sorted(phase2_config.ALL_SUBBANDS), (got, real[1][-800:])


def test_the_photometry_gets_13mhz(monkeypatch, tmp_path):
    from exopipe.phase2 import phase2_controller as PC
    _with_13(tmp_path)
    got = {}
    real_setattr = monkeypatch.setattr

    def setattr_(obj, name, value, *a, **k):                       # the helper stops at the photometry: keep what it was given
        if obj is PC and name == 'run_all_photometry':
            stop = value

            def value(wd, subbands, args, lg):
                got['measured'] = list(subbands)
                return stop(wd, subbands, args, lg)
        real_setattr(obj, name, value, *a, **k)
    monkeypatch.setattr = setattr_
    try:
        RR._run_phase2(monkeypatch, tmp_path, _good, formation=True, argv=['--imaged_only', SB, '--skip_wideband'])
    finally:
        del monkeypatch.setattr
    assert sorted(got['measured']) == sorted(IMAGED_SUBBANDS)


def _worker(task):
    """In place of _photometry_worker: a row per target and image, in no order, and the small files the real one writes"""
    out = []
    for name, targets in task['targets_by_sample']:
        for t in targets:
            os.makedirs(os.path.join(task['samples_dir'], name, t[0]))         # an error when two targets share a folder
            open(os.path.join(task['samples_dir'], name, t[0], 'cutout.fits'), 'w').close()
            if t[0] != 'set':                                               # below 30 deg: no measurement
                out += [(name, t[0], {'Target': t[0], 'Category': c, 'Interval': i, 'I_Src_Jy': 1.0})
                        for c, i in (('10min', 't0002'), ('10min', 't0001'), ('deep', ''))]
    return task['band_label'], out[::-1]


SLOTS = ('20261226_043917', '20261226_044914', '20261226_045916')
HOUR = [(s, 'deep', f'{SB}-{s}-{t}-3591s-Robust-{r}-20261226_050416-image')
        for s, t, r in (('I', 'Taper', '0.75'), ('I', 'Taper', '0'), ('I', 'NoTaper', '0.75'), ('I', 'NoTaper', '0'), ('V', 'Taper', '0'))]
TENMIN = [(s, '10min', f'{SB}-{s}-Taper-602s-Robust-0-{t}-image') for s in 'IV' for t in SLOTS]
ENDS = ('.fits', '.pbcorr.fits', '_dewarped.fits', '.pbcorr_dewarped.fits')


def _images(run, write=lambda path: open(path, 'w').close(), but=()):
    """The 44 images of a subband that Phase 2 leaves for an hour with three 10-minute intervals, by their standard names"""
    for stokes, kind, name in HOUR + TENMIN:
        d = os.path.join(run, SB, stokes, kind)
        os.makedirs(d, exist_ok=True)
        for end in ENDS:
            if name + end not in but:
                write(os.path.join(d, name + end))


def _measure(monkeypatch, tmp_path, lists, but=(), write=None):
    from astropy.coordinates import SkyCoord
    from exopipe.phase2 import phase2_controller as PC
    files = []
    for name, rows in lists.items():
        files.append(str(tmp_path / f'{name}.csv'))
        with open(files[-1], 'w') as f:
            f.write('common_name,ra_current,dec_current\n' + ''.join(f'{t},{10 + k}.0,40.0\n' for k, t in enumerate(rows)))
    if write:                                                               # real images: the real measurement
        _images(str(tmp_path / 'run'), write, but)
        monkeypatch.setattr(PC, '_solar_system_targets', lambda wd, sbs, lg: [])
    else:
        _images(str(tmp_path / 'run'), but=but)
        monkeypatch.setattr(PC, '_photometry_worker', _worker)
        monkeypatch.setattr(PC, '_solar_system_targets', lambda wd, sbs, lg: [('Jupiter', SkyCoord(80, 20, unit='deg'), 'IV', [])])
    PC.measure_imaged_only(str(tmp_path / 'run'), [SB], types.SimpleNamespace(targets=files, workers=3), PC.logger)
    return WB._csv(str(tmp_path / 'run' / SB / f'photometry_{SB}.csv'))


def test_one_table_and_no_small_files(monkeypatch, tmp_path):
    rows = _measure(monkeypatch, tmp_path, {'HWJ': ['b', 'a', 'set'], '10pc': ['a', 'c', 'a']})          # one name, two stars
    assert [(r['Sample'], r['Target'], float(r['RA_deg']), float(r['Dec_deg']), r['Interval']) for r in rows] == [
        (s, t, ra, dec, i) for s, t, ra, dec in (('HWJ', 'b', 10, 40), ('HWJ', 'a', 11, 40), ('10pc', 'a', 10, 40), ('10pc', 'c', 11, 40),
                                                 ('10pc', 'a', 12, 40), ('SolarSystem', 'Jupiter', 80, 20))
        for i in ('', 't0001', 't0002')]
    left = [f for _, _, fs in os.walk(str(tmp_path / 'run')) for f in fs if not f.endswith('.fits')]
    assert left == [f'photometry_{SB}.csv'], left
    left = [f for _, _, fs in os.walk(str(tmp_path / 'run')) for f in fs if f.endswith('.fits')]
    assert sorted(left) == sorted(n + e for _, _, n in HOUR + TENMIN for e in ENDS)


def _value(path):
    """One value per image, each different: in Jy/beam, 10-minute images by their place in the hour"""
    name = os.path.basename(path)
    end = next(k for k, e in enumerate(ENDS[::-1]) if name.endswith(e))     # 0: beam-corrected and dewarped
    hour = {n: v for (_, _, n), v in zip(HOUR, (5.0, 3.0, 7.0, 9.0, 0.5))}
    ten = {n: (3.1 if s == 'I' else 0.6) + 0.1 * k for k, t in enumerate(SLOTS) for s, _, n in TENMIN if s == n[6] and t in n}
    return {**hour, **ten}[name[:-len(ENDS[::-1][end])]] + 100.0 * end


def _write(path):
    """An image of 8 deg around the target: its value everywhere, plus 1 mJy/beam of noise"""
    import numpy as np
    from astropy.io import fits
    n = 101
    h = fits.PrimaryHDU((_value(path) + np.random.RandomState(1).normal(0, 1e-3, (1, 1, n, n))).astype('f4'))
    for k, (ctype, val, pix, step) in enumerate((('RA---SIN', 10.0, 51.0, -0.0767), ('DEC--SIN', 40.0, 51.0, 0.0767),
                                                 ('FREQ', 15.68e6, 1.0, 4.6e6), ('STOKES', 1.0, 1.0, 1.0)), 1):
        h.header.update({f'CTYPE{k}': ctype, f'CRVAL{k}': val, f'CRPIX{k}': pix, f'CDELT{k}': step})
    slot = next((t for t in SLOTS if t in path), '20261226_043420')
    h.header['DATE-OBS'] = f'2026-12-26T{slot[9:11]}:{slot[11:13]}:{slot[13:]}'
    h.header.update({'DURATION': 602.0 if '-602s-' in path else 3591.0, 'BMAJ': 0.6, 'BMIN': 0.5, 'BPA': 0.0, 'BUNIT': 'Jy/beam'})
    h.writeto(path)


@pytest.mark.parametrize('but,slots', [((), SLOTS), ((TENMIN[4][2] + ENDS[3],), (SLOTS[0], SLOTS[2]))])
def test_the_real_measurement_finds_the_images_of_today(monkeypatch, tmp_path, caplog, but, slots):
    """No stand-in: the images by the names Phase 2 gives them, each with its own value (on the real hour LST 03h 2026-12-26
    none of 392 targets was measured, since the measurement knew only the names of before the file name standard). The hour's
    Robust -0.75 image in Stokes I; a 10-minute image in Stokes I minus the hour's Robust 0 image; both beam-corrected"""
    rows = _measure(monkeypatch, tmp_path, {'HWJ': ['up']}, but=but, write=_write)          # RA 10 deg, Dec 40 deg: above 30 deg
    assert [(r['Category'], r['Interval']) for r in rows] == [('deep', '')] + [('10min', s) for s in slots], rows
    want = [(5.0, 0.5)] + [(0.1 + 0.1 * SLOTS.index(s), 0.6 + 0.1 * SLOTS.index(s)) for s in slots]
    for r, (i, v) in zip(rows, want):
        assert abs(float(r['I_Src_Jy']) - i) < 0.01 and abs(float(r['V_Src_Jy']) - v) < 0.01, (r, i, v)
        assert r['Freq_Label'] == SB and abs(float(r['Freq_MHz']) - 15.68) < 1e-6 and float(r['Elevation_deg']) > 30, r
    assert ('3 dewarped 10-minute images in Stokes I, 2 in V' in caplog.text) == bool(but), caplog.text[-500:]


@pytest.mark.parametrize('lists,but,why', [
    ({'HWJ': ['a'], 'empty': []}, (), 'no target could be read from'), ({'HWJ': ['a']}, (), 'none of 2 targets was measured')] + [
    ({'HWJ': ['a']}, (HOUR[k][2] + ENDS[3],), f'13MHz was not dewarped: 0 beam-corrected hour images in Stokes {s}, Robust {r}')
    for k, s, r in ((0, 'I', '0.75'), (1, 'I', '0'), (4, 'V', '0'))])
def test_a_measurement_without_targets_images_or_rows_is_an_error(monkeypatch, tmp_path, lists, but, why):
    if 'none of' in why:
        monkeypatch.setitem(globals(), '_worker', _nothing)
    with pytest.raises(RuntimeError, match=why):
        _measure(monkeypatch, tmp_path, lists, but=but)
    assert not os.path.exists(str(tmp_path / 'run' / SB / f'photometry_{SB}.csv'))


def _nothing(task):
    return task['band_label'], []


@pytest.mark.parametrize('fails', [False, True])
def test_phase2_measures_13mhz_when_the_others_are_left_to_phase3(monkeypatch, tmp_path, fails):
    """The front end's flags: --skip_photometry and --skip_transients. A failure there does not end the hour's Phase 2"""
    from exopipe.phase2 import phase2_controller as PC
    got = []
    _with_13(tmp_path)

    def measure(wd, subbands, args, lg):
        got.append((list(subbands), [os.path.basename(f) for f in args.targets]))
        if fails:
            raise RuntimeError('fake')
    monkeypatch.setattr(PC, 'measure_imaged_only', measure)
    flags = ['--skip_wideband', '--skip_photometry', '--skip_transients']
    status, log, _ = RR._run_phase2(monkeypatch, tmp_path, _good, formation=True, argv=['--imaged_only', SB, '--targets', 'x.csv'] + flags)
    assert status == 0 and got == [([SB], ['x.csv'])], (status, got, log[-800:])
    assert ('The photometry of 13MHz failed: RuntimeError: fake' in log) == fails, log[-800:]


# 5. the front end -----------------------------------------------------------------------------------------------------------
SMALL = {'ENGINE_SUBBAND_BYTES': 1}         # 16 subbands book 128 GB of disk; these tests write nothing and run on any machine


def test_a_new_hour_has_13mhz_on_the_gpu_route_only():
    with Gpu('sb13_gpu', front=dict(SMALL, SUBBANDS=None)) as S:
        out = S.tick([E])
        assert any(l.startswith(f'FRONT {E}') and 'x 16 subbands' in l for l in out), out
        assert S.spec()['subbands'] == list(IMAGED_SUBBANDS)
        S.run_ready()
        call = S.calls('plan')[0]
        assert call['argv'][-16:] == list(IMAGED_SUBBANDS), call['argv']
        assert S.stage('plan')['planned'] == list(IMAGED_SUBBANDS)
    with Front('sb13_cpu', front={'SUBBANDS': None}) as S:
        S.tick([E])
        assert S.spec()['subbands'] == list(phase2_config.ALL_SUBBANDS)


@pytest.mark.parametrize('subbands,allow,why', [(tuple(phase2_config.ALL_SUBBANDS), False, None),
                                                ((SB,) + SBS, False, 'front.SUBBANDS is 3 of the 15 subbands'),
                                                ((SB, '12MHz'), True, "front.SUBBANDS: ['12MHz'] not among")])
def test_an_hour_without_13mhz_is_complete(subbands, allow, why):
    with Gpu('sb13_gate', front=dict(SMALL, SUBBANDS=subbands), allow=allow) as S:
        out = S.tick([E])
        if why is None:
            assert S.names() == [_pre('plan')], out
        else:
            assert any(why in l for l in out) and S.names() == [], out


@pytest.mark.parametrize('outcome,p2', [('done', 'done'), ('done', 'without'), ('refuse', 'done')])
def test_the_hour_goes_on_with_and_without_13mhz(outcome, p2):
    from exopipe.phase3.core import driver
    with Gpu('sb13_hour', {f'p1.{SB}': [outcome], 'p2': [p2]}, front={'SUBBANDS': (SB,) + SBS}) as S:
        S.tick([E])
        out = S.through(6)
        assert any(l.startswith(f'START {E}') for l in out), out
        assert S.stage(f'p1.{SB}')['status'] == {'done': 'done', 'refuse': 'refused'}[outcome]
        call = S.calls('p2')[0]
        assert _arg(call, '--imaged_only') == SB and S.stage('wb')['status'] == 'done', call
        lists = call['argv'][call['argv'].index('--targets') + 1:]
        assert [os.path.basename(f) for f in lists] == ['Hot_Warm_Jupiters.csv', '10pc.csv', 'LPTs.csv'], call
        assert driver.imaged_only_done(S.hour(E)) == ((SB,) if (outcome, p2) == ('done', 'done') else ()), S.hour(E)


def test_a_missing_photometry_table_is_said(tmp_path):
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import front
    lst, date = E.split('_')
    spec = dict(epoch=E, lst=lst, date=date, run_label='Run_x', entry='phase1', route='gpu', subbands=[SB] + list(SBS),
                python=sys.executable, pkg_root=WB.REPO, roots={'phase1': str(tmp_path), 'phase2_work': str(tmp_path / 'work')},
                phase2={'program': ['exopipe/phase2/phase2_controller.py'], 'flags': []})
    argv, _, check = front._command(spec, 'p2', 0)
    run = os.path.join(str(tmp_path / 'work'), lst, date, _arg({'argv': argv}, '--run_label'))
    WB._touch(os.path.join(run, CFG.driver.PHASE2_READY_FILE), 1000, json.dumps({'lst': lst, 'date': date}))
    assert check(0)[:2] == ('done', None)                                   # 13 MHz was excluded: no folder
    os.makedirs(os.path.join(run, SB))
    assert check(0)[:2] == ('done', 'no photometry of 13MHz: see the log')
    WB._touch(os.path.join(run, SB, f'photometry_{SB}.csv'), 1000)
    assert check(0)[:2] == ('done', None)


def test_the_front_end_accepts_the_real_records_of_an_hour_whose_13mhz_is_refused(tmp_path, monkeypatch):
    run = WB._p1_grid_run(tmp_path)
    os.makedirs(os.path.join(run, SB))
    with open(os.path.join(run, SB, EX.REFUSAL_RECORD), 'w') as f:
        json.dump({'step': 'setup', 'reason': 'fake', 'kind': 'gate'}, f)
    made, rows = WB._p1_real_step(monkeypatch, run)
    assert made == WB._formed(WB.BANDS) and rows == []
    monkeypatch.setattr(WB, 'ALL', [SB] + list(WB.ALL))                     # the hour's spec names 13 MHz
    status, why, out = WB._front_wideband_check(run)
    assert (status, why, out['bands_not_formed']) == ('done', None, []), (status, why)


def test_no_13mhz_no_option():
    with Gpu('sb13_none') as S:
        S.tick([E])
        S.through(6)
        assert '--imaged_only' not in S.calls('p2')[0]['argv']


def test_an_hour_with_nothing_but_13mhz_is_refused():
    plan = dict({f'p1.{sb}': ['refuse'] for sb in SBS}, wb=['refuse'])
    with Gpu('sb13_alone', plan, front={'SUBBANDS': (SB,) + SBS}) as S:
        S.tick([E])
        out = S.through(6)
        assert S.stage('wb')['status'] == 'refused' and S.hour(E)['state'] == 'finished', (S.stage('wb'), out)
        assert not S.calls('p2')


# 6. the raw data ------------------------------------------------------------------------------------------------------------
def test_the_raw_data_of_13mhz_on_the_front_ends_evidence(tmp_path):
    from exopipe.phase3.core import driver
    run = str(tmp_path / 'Science_x')
    images = [os.path.join(run, SB, s, 'deep', f'{SB}-{s}-Taper-3591s-Robust-0-20261226_050416-image.fits') for s in 'IV']
    for i in images:
        WB._touch(i, 1000, 'x')
    hour = lambda **k: dict({'phase2_run': run, 'front': {'outcome': 'done', 'stages': {f'p1.{SB}': 'done'}}}, **k)     # noqa: E731
    done = driver.imaged_only_done
    assert done(hour()) == (SB,)
    assert done(hour(front={'outcome': 'done', 'stages': {f'p1.{SB}': 'refused'}})) == ()
    assert done(hour(front={'outcome': 'done', 'stages': {}})) == () == done(hour(front=None))
    assert done(hour(front={'outcome': 'failed', 'stages': {f'p1.{SB}': 'done'}})) == ()
    assert done(hour(phase2_run=None)) == () == done(hour(phase2_run=str(tmp_path / 'gone')))
    path = os.path.join(run, 'excluded_subbands.csv')
    with open(path, 'w') as f:
        f.write('subband,reason\n18MHz,"dirty, noisy"\n')
    assert done(hour()) == (SB,)
    with open(path, 'a') as f:
        f.write('13MHz,"refused, fake"\n')
    assert done(hour()) == ()
    os.remove(path)
    assert done(hour()) == (SB,)
    # Phase 2 did not take it, with or without a word: no images in Stokes I or V, an empty file, the folder renamed or missing
    for i in images:
        os.rename(i, i + '.away')
        assert done(hour()) == (), i
        open(i, 'w').close()
        assert done(hour()) == (), i
        os.remove(i), os.makedirs(i)                                        # a folder by the name of an image
        assert done(hour()) == (), i
        os.rmdir(i), os.rename(i + '.away', i)
        assert done(hour()) == (SB,)
    os.rename(os.path.join(run, SB), os.path.join(run, SB + '.excluded'))
    assert done(hour()) == ()
    shutil.rmtree(os.path.join(run, SB + '.excluded'))
    assert done(hour()) == ()


def test_an_hours_record_names_13mhz_beside_the_15_and_never_alone(tmp_path):
    import test_drive as TD
    from exopipe.phase3.config import CFG
    from exopipe.phase3.core import driver
    front = {'outcome': 'done', 'stages': {f'p1.{SB}': 'done'}}
    ok, nothing = {sb: {'done': 1} for sb in SBS}, {sb: {'refused': 1} for sb in SBS}
    with TD.Scenario('retention13', TD.CHAIN3):
        CFG.set('driver.RETENTION_EVIDENCE_STEPS', ('s1', 's2'))
        for steps, f, want in ((ok, front, (SB,) + tuple(SBS)), (ok, dict(front, stages={}), tuple(SBS)), (nothing, front, None)):
            j, h, rec = TD._rt_case(steps=[('done', steps), ('done', steps)])
            for s in 'IV':
                WB._touch(str(tmp_path / SB / s / 'deep' / f'{SB}-{s}-Taper-3591s-Robust-0-x-image.fits'), 1000, 'x')
            assert driver.retention_subbands(j, dict(h, phase2_run=str(tmp_path), front=f), rec)[0] == want


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
