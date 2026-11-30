#!/usr/bin/env python3
"""A wideband band, and Full, is formed only from EVERY one of its member subbands, never from a subset, in Phase 1's science
aggregation (post_process_science) and in Phase 2's wideband formation (phase2_science_agg). Gregg 2026-10-23: "If a subband
is missing the wideband does not get created" (and 2026-07-09: a wideband product is formed only when all of its constituent
subbands exist).

1. Phase 1: a member that crashed (no image, no refusal record) or never ran blocks its band and Full; the night record
   QA/missing_subbands.csv names each missing member with the reason "missing: no images and no refusal record" and the bands
   it blocked (a refused member stays in QA/refused_subbands.csv; a member re-imaged after a refusal, or 13 MHz, is not
   named); every member present forms every band and Full, and QA/wideband_not_formed.csv is the header alone; a member
   without one product's image (or one 10-minute interval's) blocks that product of its band and of Full, and nothing else.
2. Phase 2: a member without a valid V deep image (its inverse-variance weight) blocks its band and Full; a member without
   one product's image or one interval's blocks that product; Full is made only from all three bands' products (a variant
   two bands have, or a band image that cannot be read, is not formed).
Data-free: casacore, casatasks and bdsf stubbed where absent; everything under pytest's tmp_path.
"""
import csv
import json
import os
import sys
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
os.environ.setdefault('NUMPY_MADVISE_HUGEPAGE', '0')


def _stub_missing():
    """The data-free runner has no casacore, casatasks or bdsf: stub the names the aggregation modules import."""
    try:
        import casacore.tables  # noqa: F401
    except ImportError:
        casacore = types.ModuleType('casacore')
        tables = types.ModuleType('casacore.tables')
        tables.table = None
        casacore.tables = tables
        sys.modules['casacore'], sys.modules['casacore.tables'] = casacore, tables
    try:
        import casatasks  # noqa: F401
    except ImportError:
        casatasks = types.ModuleType('casatasks')
        casatasks.casalog, casatasks.concat, casatasks.flagdata = None, None, None
        sys.modules['casatasks'] = casatasks
    for name in ('bdsf', 'h5py'):
        try:
            __import__(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)


_stub_missing()
from exopipe.common import exclusions as EX                          # noqa: E402

ALL = ('18MHz', '23MHz', '27MHz', '32MHz', '36MHz', '41MHz', '46MHz', '50MHz', '55MHz', '59MHz', '64MHz', '69MHz', '73MHz',
       '78MHz', '82MHz')
BANDS = {'Red': ALL[:5], 'Green': ALL[5:10], 'Blue': ALL[10:]}
MISSING = 'missing: no images and no refusal record'


def _touch(path, t=1000, text=''):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write(text)
    os.utime(path, (t, t))


def _csv(path):
    with open(path, newline='') as fh:
        return list(csv.DictReader(fh))


def test_the_members_are_the_configured_bands():
    assert {b: EX.wideband_members(b) for b in BANDS} == BANDS
    assert EX.wideband_members('Full') == ALL
    assert EX.wideband_gaps('Green', ALL) == [] and EX.wideband_gaps('Green', ('41MHz', '50MHz')) == ['46MHz', '55MHz', '59MHz']
    assert EX.MISSING_REASON == MISSING


# 1. Phase 1's science aggregation (post_process_science) -------------------------------------------------------------------
# every product a member makes: the V deep image (the weight), I deep Taper and NoTaper at Briggs 0 and -0.75, two 10-minute
# intervals of I and V
P1_FILES = ('V/deep/{sb}-V-Taper-Deep-Robust-0-image_dewarped.fits',
            'I/deep/{sb}-I-Taper-Deep-Robust-0-image_dewarped.fits',
            'I/deep/{sb}-I-Taper-Deep-Robust-0.75-image_dewarped.fits',
            'I/deep/{sb}-I-NoTaper-Deep-Robust-0-image_dewarped.fits',
            'I/deep/{sb}-I-NoTaper-Deep-Robust-0.75-image_dewarped.fits',
            'I/10min/{sb}-I-Taper-10min-t1-Robust-0-image_dewarped.fits',
            'I/10min/{sb}-I-Taper-10min-t2-Robust-0-image_dewarped.fits',
            'V/10min/{sb}-V-Taper-10min-t1-Robust-0-image_dewarped.fits',
            'V/10min/{sb}-V-Taper-10min-t2-Robust-0-image_dewarped.fits')
P1_BAND = ('I_deep_Taper_Robust-0', 'I_10min_Taper_Robust-0_t0001', 'I_10min_Taper_Robust-0_t0002', 'V_deep_Taper_Robust-0',
           'V_10min_Taper_Robust-0_t0001', 'V_10min_Taper_Robust-0_t0002', 'I_deep_NoTaper_Robust-0',
           'I_deep_NoTaper_Robust-0.75', 'I_deep_Taper_Robust-0.75')
P1_FULL = ('V_deep_Taper_Robust-0', 'I_deep_Taper_Robust-0', 'I_deep_Taper_Robust-0.75', 'I_deep_NoTaper_Robust-0',
           'I_deep_NoTaper_Robust-0.75')


def _p1_run_dir(tmp_path, without=()):
    """A Phase 1 run directory with every member's products; without: (subband, file pattern) pairs not made."""
    run_dir = str(tmp_path / 'lustre' / '05h' / '2025-11-01' / 'Run_test')
    for sb in ALL:
        for pat in P1_FILES:
            if (sb, pat) not in without and (sb, '*') not in without:
                _touch(os.path.join(run_dir, sb, pat.format(sb=sb)))
    return run_dir


def _p1_stack(monkeypatch, run_dir):
    from exopipe.phase1 import post_process_science as PPS
    stacked = []

    def stack(img_list, weights, out_path, history, center_freq_hz=None):
        stacked.append((os.path.basename(out_path)[len('Wideband_'):-len('.fits')], list(img_list)))
        return False
    monkeypatch.setattr(PPS, 'get_inner_rms', lambda p: 0.01)
    monkeypatch.setattr(PPS, '_stack_images', stack)
    monkeypatch.setattr(PPS, 'trans_tools', None)
    refused = PPS.record_refused_subbands(run_dir)
    missing = PPS.record_missing_subbands(run_dir, refused)
    PPS.run_wideband_stacking(run_dir, None, refused, missing)
    rows = [(r['band'], r['product'], r['reason']) for r in _csv(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv'))]
    return PPS, dict(stacked), rows


def _formed(bands, full=True):
    return {f'{b}_{p}' for b in bands for p in P1_BAND} | ({f'Full_{p}' for p in P1_FULL} if full else set())


def test_every_member_present_forms_every_band_and_full(tmp_path, monkeypatch):
    run_dir = _p1_run_dir(tmp_path)
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    assert set(stacked) == _formed(BANDS), sorted(set(stacked) ^ _formed(BANDS))
    for name, imgs in stacked.items():
        members = ALL if name.startswith('Full_') else BANDS[name.split('_')[0]]
        assert sorted(p.split(os.sep)[-4] for p in imgs) == sorted(members), (name, imgs)
    assert rows == [] and PPS.WIDEBAND_NOT_FORMED == []
    assert open(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv')).read().strip() == 'band,product,reason'
    assert _csv(os.path.join(run_dir, 'QA', 'missing_subbands.csv')) == [] and PPS.MISSING_SUBBANDS == {}


def test_a_crashed_member_blocks_its_band_and_full(tmp_path, monkeypatch):
    """50 MHz crashed (exit 1: its directory holds a log, no image and no refusal record); 55 MHz never ran (no directory)"""
    run_dir = _p1_run_dir(tmp_path, without=(('50MHz', '*'), ('55MHz', '*')))
    _touch(os.path.join(run_dir, '50MHz', 'process_subband.log'), text='Traceback (most recent call last):\n')
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    assert set(stacked) == _formed(('Red', 'Blue'), full=False), sorted(stacked)
    assert not any('/50MHz/' in p or '/55MHz/' in p for imgs in stacked.values() for p in imgs)
    assert [(b, p) for b, p, _ in rows] == [('Green', 'every product'), ('Full', 'every product')], rows
    for _, _, why in rows:
        assert f'50MHz {MISSING}' in why and f'55MHz {MISSING}' in why, why


def test_the_night_record_names_each_missing_member(tmp_path, monkeypatch):
    """missing: 50 MHz (crashed) and 55 MHz (never ran); not missing: 46 MHz (refused: its own record), 64 MHz (re-imaged
    after an earlier attempt's refusal), 13 MHz (in no band; absent)"""
    run_dir = _p1_run_dir(tmp_path, without=(('46MHz', '*'), ('50MHz', '*'), ('55MHz', '*')))
    os.makedirs(os.path.join(run_dir, '50MHz'))
    for sb, t in (('46MHz', 2000), ('64MHz', 500)):
        _touch(os.path.join(run_dir, sb, EX.REFUSAL_RECORD), t,
               json.dumps(dict(status='refused', step='hot-baseline step', reason='test', time_utc='2025-11-01T12:00:00Z')))
    from exopipe.phase1 import post_process_science as PPS
    refused = PPS.record_refused_subbands(run_dir)
    missing = PPS.record_missing_subbands(run_dir, refused)
    assert list(refused) == ['46MHz'] and missing == {'50MHz': MISSING, '55MHz': MISSING} == PPS.MISSING_SUBBANDS
    rows = _csv(os.path.join(run_dir, 'QA', 'missing_subbands.csv'))
    assert [(r['subband'], r['reason'], r['bands_not_formed']) for r in rows] == [
        ('50MHz', MISSING, 'Full;Green'), ('55MHz', MISSING, 'Full;Green')], rows
    assert [r['subband'] for r in _csv(os.path.join(run_dir, 'QA', 'refused_subbands.csv'))] == ['46MHz']
    assert PPS.bands_not_formed({'13MHz': 'x'}) == set() and PPS.bands_not_formed({'18MHz': 'x'}) == {'Red', 'Full'}


def test_a_member_without_one_product_blocks_that_product_only(tmp_path, monkeypatch):
    """73 MHz has no I deep NoTaper Briggs 0 image; 82 MHz has no second V 10-minute interval"""
    run_dir = _p1_run_dir(tmp_path, without=(('73MHz', P1_FILES[3]), ('82MHz', P1_FILES[8])))
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    gone = {'Blue_I_deep_NoTaper_Robust-0', 'Blue_V_10min_Taper_Robust-0_t0002', 'Full_I_deep_NoTaper_Robust-0'}
    assert set(stacked) == _formed(BANDS) - gone, sorted(set(stacked) ^ (_formed(BANDS) - gone))
    assert rows == [('Blue', 'V 10min Taper Robust-0 t0002', 'no interval t0002 image from member(s) 82MHz'),
                    ('Blue', 'I deep NoTaper Robust-0', 'no image from member(s) 73MHz'),
                    ('Full', 'I deep NoTaper Robust-0', 'no image from member(s) 73MHz')], rows


def test_the_aggregation_records_missing_members_before_stacking():
    """read from the syntax tree of post_process_science's __main__ block"""
    import ast
    src = open(os.path.join(REPO, 'exopipe', 'phase1', 'post_process_science.py'), encoding='utf-8').read()
    main = [n for n in ast.parse(src).body if isinstance(n, ast.If) and 'name' in ast.dump(n.test)][-1]
    calls = [ast.dump(s.value) for s in main.body if isinstance(s, (ast.Expr, ast.Assign)) and isinstance(s.value, ast.Call)]
    want = ['record_missing_subbands(args.run_dir, refused)',
            'run_wideband_stacking(args.run_dir, args.catalog, refused, missing)']
    pos = [calls.index(ast.dump(ast.parse(w, mode='eval').body)) for w in want]
    assert pos == sorted(pos), want


# 2. Phase 2's wideband formation (phase2_science_agg) ----------------------------------------------------------------------
def _p2_files(sb):
    out = []
    for pol, tapers, robusts in (('I', ('Taper', 'NoTaper'), ('0', '0.75')), ('V', ('Taper',), ('0',))):
        for taper in tapers:
            for robust in robusts:
                for pb in ('', '.pbcorr'):
                    out.append(f'{pol}/deep/{sb}-{pol}-{taper}-Robust-{robust}-image{pb}_dewarped.fits')
        for k in (0, 1):
            for pb in ('', '.pbcorr'):
                out.append(f'{pol}/10min/{sb}-{pol}-Taper-Robust-0-20241222_08{k}000-image{pb}_dewarped.fits')
    return out


def _p2_run_dir(tmp_path, without=()):
    run_dir = str(tmp_path / 'phase2' / '10h' / '2024-12-22' / 'Run_test')
    for sb in ALL:
        for rel in _p2_files(sb):
            if not any(sb == s and part in rel for s, part in without):
                _touch(os.path.join(run_dir, sb, rel))
    return run_dir


class _Pool:
    """concurrent.futures.ProcessPoolExecutor, in this process"""
    def __init__(self, max_workers=None):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def map(self, fn, it):
        return map(fn, it)


def _p2_stack(monkeypatch, run_dir, skip_bands=()):
    import concurrent.futures
    from exopipe.phase2 import phase2_science_agg as PA
    stacked, full = [], []

    def stack(img_list, weights, out_path, history, center_freq_hz, **k):
        stacked.append((os.path.basename(out_path), list(img_list)))
        _touch(out_path, 3000)
        return True
    for name, fn in (('run_flux_check', lambda rd: None), ('get_inner_rms', lambda p: 0.01),
                     ('_plot_thermal_noise', lambda *a, **k: None), ('_generate_dewarp_summary', lambda *a, **k: None),
                     ('_stamp_subband_thermnoi', lambda *a, **k: 0), ('_stamp_wideband_thermnoi', lambda *a, **k: 0),
                     ('_generate_3color_pngs', lambda *a, **k: None), ('_stack_images', stack),
                     ('_create_one_full_product', lambda task: full.append(task[0]) or 1)):
        monkeypatch.setattr(PA, name, fn)
    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', _Pool)
    PA._10min_accumulator.clear()
    PA.run_wideband_stacking(run_dir, skip_bands=set(skip_bands))
    rows = [(r['band'], r['product'], r['reason'])
            for r in _csv(os.path.join(run_dir, 'QA', '2024-12-22_10h_wideband_not_formed.csv'))]
    return dict(stacked), sorted(full), rows


P2_PER_BAND = 16      # deep: I Taper and NoTaper at Briggs 0 and -0.75 + V; pbcorr I Taper both + V; 10-minute I, V, pbcorr x 2


def test_phase2_every_member_present_forms_every_band_and_full(tmp_path, monkeypatch):
    stacked, full, rows = _p2_stack(monkeypatch, _p2_run_dir(tmp_path))
    assert len(stacked) == 3 * P2_PER_BAND and len(full) == P2_PER_BAND and rows == [], (len(stacked), len(full), rows)
    for name, imgs in stacked.items():
        assert sorted(p.split(os.sep)[-4] for p in imgs) == sorted(BANDS[name.split('_')[0]]), (name, imgs)


def test_phase2_a_member_without_its_weight_blocks_its_band_and_full(tmp_path, monkeypatch):
    stacked, full, rows = _p2_stack(monkeypatch, _p2_run_dir(tmp_path, without=(('41MHz', 'V/deep/'),)))
    assert {n.split('_')[0] for n in stacked} == {'Red', 'Blue'} and len(stacked) == 2 * P2_PER_BAND and full == [], stacked
    assert rows == [('Green', 'every product', 'member(s) without a valid V deep image for the inverse-variance weight: '
                                               '41MHz'),
                    ('Full', 'every product', 'band(s) not formed: Green')], rows


def test_phase2_a_member_without_one_product_or_interval_blocks_that_product(tmp_path, monkeypatch):
    run_dir = _p2_run_dir(tmp_path, without=(('73MHz', 'I/deep/73MHz-I-NoTaper-Robust-0-image_dewarped'),
                                             ('82MHz', 'V/10min/82MHz-V-Taper-Robust-0-20241222_081000-image_dewarped')))
    stacked, full, rows = _p2_stack(monkeypatch, run_dir)
    assert len(stacked) == 3 * P2_PER_BAND - 2 and len(full) == P2_PER_BAND - 2, (len(stacked), len(full))
    gone = {'Blue_I_deep_NoTaper_Robust-0_dewarped_20241222_LST10h.fits',
            'Blue_V_10min_Taper_Robust-0_dewarped_20241222_LST10h_t0002.fits'}
    assert not gone & set(stacked), sorted(gone & set(stacked))
    # 73 MHz's Briggs -0.75 NoTaper image never stands in for its missing Briggs 0 one
    for name, imgs in stacked.items():
        if '_Robust-0_' in name:
            assert not any('Robust-0.75' in os.path.basename(p) for p in imgs), (name, imgs)
    assert rows == [('Blue', 'I deep NoTaper Robust-0', 'no image from member(s) 73MHz'),
                    ('Blue', 'V 10min Taper Robust-0 t0002', 'no image of the interval from member(s) 82MHz'),
                    ('Full', 'I/deep/I_deep_NoTaper_Robust-0_dewarped_20241222_LST10h.fits',
                     'no such product of band(s) Blue'),
                    ('Full', 'V/10min/V_10min_Taper_Robust-0_dewarped_20241222_LST10h_t0002.fits',
                     'no such product of band(s) Blue')], rows


def test_phase2_controller_skips_are_recorded(tmp_path, monkeypatch):
    stacked, full, rows = _p2_stack(monkeypatch, _p2_run_dir(tmp_path), skip_bands={'Blue', 'Full'})
    assert {n.split('_')[0] for n in stacked} == {'Red', 'Green'} and full == []
    assert [(b, p) for b, p, _ in rows] == [('Blue', 'every product'), ('Full', 'every product')], rows


def test_phase2_full_is_never_made_from_two_bands(tmp_path):
    """_create_one_full_product: a band image that cannot be read leaves two, and nothing is made"""
    import numpy as np
    from astropy.io import fits
    from exopipe.phase2 import phase2_science_agg as PA
    paths = {}
    for b in ('Red', 'Green'):
        paths[b] = str(tmp_path / f'{b}.fits')
        fits.PrimaryHDU(np.ones((4, 4), dtype='f4')).writeto(paths[b])
    paths['Blue'] = str(tmp_path / 'Blue_unreadable.fits')
    task = ('I/deep/x.fits', paths, {'Red': 1.0, 'Green': 1.0, 'Blue': 1.0}, {'Red': 5, 'Green': 5, 'Blue': 5},
            50e6, 18e6, 85e6, 15, str(tmp_path))
    assert PA._create_one_full_product(task) is None


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
