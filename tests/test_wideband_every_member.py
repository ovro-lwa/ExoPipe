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
3. The one exception, 18 MHz (Gregg 2026-10-17: "Red can be built without 18 MHz, i.e. using just the 4 other subbands";
   "Henceforth, Full can also exist if 18 MHz is excluded"): refused, missing, or without a product's image or an interval's,
   Red forms from the other 4 members and Full from the other 14 (Phase 2: Red-without-18 + Green + Blue), no 18 MHz file
   read; each such product is named in QA/wideband_carveout.csv with the reason "formed without 18 MHz (carve-out, Gregg
   2026-10-17)", carries that HISTORY card, and its NSTACK counts the members stacked. 18 MHz with another Red member absent
   still blocks Red and Full. The constant equals Phase 3's (frames_sublst.WIDEBAND_OPTIONAL, exclusions.SUBBAND_ONLY,
   catalog_omission.WIDEBAND_EXCEPT).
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


def _p1_stack(monkeypatch, run_dir, seen=None):
    """(module, {product name: its stack inputs}, rows of QA/wideband_not_formed.csv); seen (a dict) gets 'history' ({product
    name: the HISTORY passed}), 'rms' (the files measured for a weight) and 'carveout' (rows of QA/wideband_carveout.csv)"""
    from exopipe.phase1 import post_process_science as PPS
    stacked = []
    seen = {} if seen is None else seen
    seen.update(history={}, rms=[])

    def stack(img_list, weights, out_path, history, center_freq_hz=None):
        name = os.path.basename(out_path)[len('Wideband_'):-len('.fits')]
        stacked.append((name, list(img_list)))
        seen['history'][name] = history
        return True
    monkeypatch.setattr(PPS, 'get_inner_rms', lambda p: seen['rms'].append(p) or 0.01)
    monkeypatch.setattr(PPS, '_stack_images', stack)
    monkeypatch.setattr(PPS, '_make_3color_png', lambda *a, **k: None)
    monkeypatch.setattr(PPS, 'trans_tools', None)
    refused = PPS.record_refused_subbands(run_dir)
    missing = PPS.record_missing_subbands(run_dir, refused)
    PPS.run_wideband_stacking(run_dir, None, refused, missing)
    rows = [(r['band'], r['product'], r['reason']) for r in _csv(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv'))]
    seen['carveout'] = [(r['band'], r['product'], r['reason'])
                        for r in _csv(os.path.join(run_dir, 'QA', 'wideband_carveout.csv'))]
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
    assert PPS.bands_not_formed({'13MHz': 'x'}) == set() and PPS.bands_not_formed({'23MHz': 'x'}) == {'Red', 'Full'}
    assert PPS.bands_not_formed({'18MHz': 'x'}) == set()      # the carve-out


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


def _p2_stack(monkeypatch, run_dir, skip_bands=(), seen=None):
    """({band image name: its stack inputs}, sorted Full variant keys, rows of the not-formed record); seen (a dict) gets
    'history', 'rms', 'tasks' (each Full task) and 'carveout' (rows of the carve-out record)"""
    import concurrent.futures
    from exopipe.phase2 import phase2_science_agg as PA
    stacked, full = [], []
    seen = {} if seen is None else seen
    seen.update(history={}, rms=[], tasks=[])

    def stack(img_list, weights, out_path, history, center_freq_hz, **k):
        stacked.append((os.path.basename(out_path), list(img_list)))
        seen['history'][os.path.basename(out_path)] = history
        _touch(out_path, 3000)
        return True
    for name, fn in (('run_flux_check', lambda rd: None), ('get_inner_rms', lambda p: seen['rms'].append(p) or 0.01),
                     ('_plot_thermal_noise', lambda *a, **k: None), ('_generate_dewarp_summary', lambda *a, **k: None),
                     ('_stamp_subband_thermnoi', lambda *a, **k: 0), ('_stamp_wideband_thermnoi', lambda *a, **k: 0),
                     ('_generate_3color_pngs', lambda *a, **k: None), ('_stack_images', stack),
                     ('_create_one_full_product', lambda task: seen['tasks'].append(task) or full.append(task[0]) or 1)):
        monkeypatch.setattr(PA, name, fn)
    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', _Pool)
    PA._10min_accumulator.clear()
    PA.run_wideband_stacking(run_dir, skip_bands=set(skip_bands))
    rows = [(r['band'], r['product'], r['reason'])
            for r in _csv(os.path.join(run_dir, 'QA', '2024-12-22_10h_wideband_not_formed.csv'))]
    seen['carveout'] = [(r['band'], r['product'], r['reason'])
                        for r in _csv(os.path.join(run_dir, 'QA', '2024-12-22_10h_wideband_carveout.csv'))]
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
            50e6, 18e6, 85e6, 15, str(tmp_path), ())
    assert PA._create_one_full_product(task) is None


# 3. The 18 MHz carve-out (Gregg 2026-10-17) ------------------------------------------------------------------------------
R18 = 'formed without 18 MHz (carve-out, Gregg 2026-10-17)'


def _carved(history):
    return isinstance(history, list) and history[-1] == EX.CARVEOUT_HISTORY


def test_the_optional_member_is_the_phase3_constant():
    """exclusions.WIDEBAND_OPTIONAL equals the Phase 3 constants (read from their source: the Phase 3 config is not imported)"""
    import ast

    def const(rel, cls, key):
        tree = ast.parse(open(os.path.join(REPO, rel), encoding='utf-8').read())
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls:
                for st in node.body:
                    if isinstance(st, ast.Assign) and any(getattr(t, 'id', None) == key for t in st.targets):
                        return ast.literal_eval(st.value)
        raise AssertionError(f'{rel}: no {cls}.{key}')
    assert EX.WIDEBAND_OPTIONAL == ('18MHz',) and EX.CARVEOUT_REASON == R18
    assert const('exopipe/phase3/config/steps/frames.py', 'frames_sublst', 'WIDEBAND_OPTIONAL') == EX.WIDEBAND_OPTIONAL
    assert const('exopipe/phase3/config/shared.py', 'exclusions', 'SUBBAND_ONLY') == EX.WIDEBAND_OPTIONAL
    assert const('exopipe/phase3/config/steps/catalog.py', 'catalog_omission', 'WIDEBAND_EXCEPT') == EX.WIDEBAND_OPTIONAL


def test_only_18mhz_is_optional():
    f = EX.wideband_bands_not_formed
    assert f(()) == set() and f({'18MHz'}) == set() and f({'13MHz'}) == set()
    assert f({'18MHz', '23MHz'}) == f({'23MHz'}) == {'Red', 'Full'} and f({'18MHz', '41MHz'}) == {'Green', 'Full'}
    assert EX.wideband_gaps('Red', BANDS['Red'][1:]) == [] and EX.wideband_left_out('Red', BANDS['Red'][1:]) == ['18MHz']
    assert EX.wideband_gaps('Full', ALL[1:]) == [] and EX.wideband_left_out('Full', ALL[1:]) == ['18MHz']
    assert EX.wideband_gaps('Red', ('18MHz', '27MHz', '32MHz', '36MHz')) == ['23MHz']
    assert EX.wideband_left_out('Red', BANDS['Red']) == [] and EX.wideband_left_out('Green', BANDS['Green'][1:]) == []


def test_a_refused_18mhz_leaves_red_from_4_and_full_from_14(tmp_path, monkeypatch):
    """18 MHz refused: its REFUSED.json is newer than its images, which an earlier attempt left in place"""
    run_dir = _p1_run_dir(tmp_path)
    _touch(os.path.join(run_dir, '18MHz', EX.REFUSAL_RECORD), 2000,
           json.dumps(dict(status='refused', step='hot-baseline step', reason='test', time_utc='2025-11-01T12:00:00Z')))
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir, seen)
    assert set(stacked) == _formed(BANDS) and rows == [], (sorted(set(stacked) ^ _formed(BANDS)), rows)
    for name, imgs in stacked.items():
        band = name.split('_')[0]
        want = ALL[1:] if band == 'Full' else BANDS[band][1:] if band == 'Red' else BANDS[band]
        assert sorted(p.split(os.sep)[-4] for p in imgs) == sorted(want), (name, imgs)
        assert _carved(seen['history'][name]) == (band in ('Red', 'Full')), (name, seen['history'][name])
    assert seen['rms'] and not any('18MHz' in p for p in seen['rms'])     # not even read for its weight
    assert seen['carveout'] == ([('Red', n.replace('_', ' '), R18) for n in P1_BAND]
                                + [('Full', n.replace('_', ' '), R18) for n in P1_FULL]), seen['carveout']
    assert [(r['subband'], r['bands_not_formed']) for r in _csv(os.path.join(run_dir, 'QA', 'refused_subbands.csv'))] == [
        ('18MHz', '')]


def test_18mhz_and_another_red_member_missing_block_red_and_full(tmp_path, monkeypatch):
    run_dir = _p1_run_dir(tmp_path, without=(('18MHz', '*'), ('23MHz', '*')))
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir, seen)
    assert set(stacked) == _formed(('Green', 'Blue'), full=False), sorted(stacked)
    assert [(b, p) for b, p, _ in rows] == [('Red', 'every product'), ('Full', 'every product')], rows
    assert all(f'23MHz {MISSING}' in why for _, _, why in rows) and seen['carveout'] == [], (rows, seen['carveout'])
    assert [(r['subband'], r['bands_not_formed']) for r in _csv(os.path.join(run_dir, 'QA', 'missing_subbands.csv'))] == [
        ('18MHz', ''), ('23MHz', 'Full;Red')]


def test_a_missing_23mhz_blocks_red_with_18mhz_present(tmp_path, monkeypatch):
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, _p1_run_dir(tmp_path, without=(('23MHz', '*'),)), seen)
    assert set(stacked) == _formed(('Green', 'Blue'), full=False), sorted(stacked)
    assert [(b, p) for b, p, _ in rows] == [('Red', 'every product'), ('Full', 'every product')], rows
    assert seen['carveout'] == []


def test_18mhz_without_one_product_or_interval_leaves_that_product_without_it(tmp_path, monkeypatch):
    """18 MHz has no I deep NoTaper Briggs 0 image and no second V 10-minute interval: those products of Red and Full form
    without it; every other product holds it"""
    run_dir = _p1_run_dir(tmp_path, without=(('18MHz', P1_FILES[3]), ('18MHz', P1_FILES[8])))
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir, seen)
    carved = {'Red_I_deep_NoTaper_Robust-0', 'Red_V_10min_Taper_Robust-0_t0002', 'Full_I_deep_NoTaper_Robust-0'}
    assert set(stacked) == _formed(BANDS) and rows == [], (sorted(set(stacked) ^ _formed(BANDS)), rows)
    for name, imgs in stacked.items():
        band = name.split('_')[0]
        want = ALL if band == 'Full' else BANDS[band]
        want = [sb for sb in want if sb != '18MHz' or name not in carved]
        assert sorted(p.split(os.sep)[-4] for p in imgs) == sorted(want), (name, imgs)
        assert _carved(seen['history'][name]) == (name in carved), name
    assert seen['carveout'] == [('Red', 'V 10min Taper Robust-0 t0002', R18), ('Red', 'I deep NoTaper Robust-0', R18),
                                ('Full', 'I deep NoTaper Robust-0', R18)], seen['carveout']


def test_phase2_full_is_formed_from_red_without_18mhz_and_green_and_blue(tmp_path, monkeypatch):
    """18 MHz refused or excluded: the controller renamed its work directory to 18MHz.excluded, its images still there"""
    from exopipe.common import phase2_config as cfg
    run_dir = _p2_run_dir(tmp_path)
    os.rename(os.path.join(run_dir, '18MHz'), os.path.join(run_dir, '18MHz.excluded'))
    seen = {}
    stacked, full, rows = _p2_stack(monkeypatch, run_dir, seen=seen)
    assert rows == [] and len(stacked) == 3 * P2_PER_BAND and len(full) == P2_PER_BAND, (rows, len(stacked), len(full))
    for name, imgs in stacked.items():
        band = name.split('_')[0]
        assert sorted(p.split(os.sep)[-4] for p in imgs) == sorted(BANDS[band][1:] if band == 'Red' else BANDS[band]), name
        assert _carved(seen['history'][name]) == (band == 'Red'), name
    assert seen['rms'] and not any('18MHz' in p for p in seen['rms'])
    for variant, paths, weights, nstack, center, lo, hi, total, _, notes in seen['tasks']:
        assert nstack == {'Red': 4, 'Green': 5, 'Blue': 5} and total == 14 and notes == (EX.CARVEOUT_HISTORY,), variant
        assert weights['Red'] == pytest.approx(4e4) and lo == cfg.SUBBAND_FREQ_HZ['23MHz']['lo'], (variant, weights, lo)
        assert all(os.path.basename(paths[b]).startswith(b + '_') for b in ('Red', 'Green', 'Blue')), paths
    assert [b for b, _, _ in seen['carveout']] == ['Red'] * P2_PER_BAND + ['Full'] * P2_PER_BAND, seen['carveout']
    assert {why for _, _, why in seen['carveout']} == {R18}


def test_phase2_18mhz_without_one_product_or_interval(tmp_path, monkeypatch):
    run_dir = _p2_run_dir(tmp_path, without=(('18MHz', 'I/deep/18MHz-I-NoTaper-Robust-0-image_dewarped'),
                                             ('18MHz', 'V/10min/18MHz-V-Taper-Robust-0-20241222_081000-image_dewarped')))
    seen = {}
    stacked, full, rows = _p2_stack(monkeypatch, run_dir, seen=seen)
    assert rows == [] and len(stacked) == 3 * P2_PER_BAND and len(full) == P2_PER_BAND, (rows, len(stacked), len(full))
    carved = {'Red_I_deep_NoTaper_Robust-0_dewarped_20241222_LST10h.fits',
              'Red_V_10min_Taper_Robust-0_dewarped_20241222_LST10h_t0002.fits'}
    for name, imgs in stacked.items():
        members = [p.split(os.sep)[-4] for p in imgs]
        assert ('18MHz' in members) == (name.startswith('Red_') and name not in carved), (name, imgs)
        assert _carved(seen['history'][name]) == (name in carved), name
        if name in carved:     # 18 MHz's Briggs -0.75 image never stands in for its missing Briggs 0 one
            assert not any('Robust-0.75' in os.path.basename(p) for p in imgs), (name, imgs)
    v14 = {'I/deep/I_deep_NoTaper_Robust-0_dewarped_20241222_LST10h.fits',
           'V/10min/V_10min_Taper_Robust-0_dewarped_20241222_LST10h_t0002.fits'}
    for task in seen['tasks']:
        assert (task[7], task[9]) == ((14, (EX.CARVEOUT_HISTORY,)) if task[0] in v14 else (15, ())), task[0]
    assert seen['carveout'] == [('Red', 'I deep NoTaper Robust-0', R18), ('Red', 'V 10min Taper Robust-0 t0002', R18)] + [
        ('Full', v, R18) for v in sorted(v14)], seen['carveout']


def test_phase2_full_never_takes_an_earlier_attempts_band_image(tmp_path, monkeypatch):
    """73 MHz has no I deep NoTaper Briggs 0 image, so Blue's is not formed; an earlier attempt's Blue image of that product,
    left in the run directory, never stands in for it in Full"""
    run_dir = _p2_run_dir(tmp_path, without=(('73MHz', 'I/deep/73MHz-I-NoTaper-Robust-0-image_dewarped'),))
    _touch(os.path.join(run_dir, 'Blue', 'I', 'deep', 'Blue_I_deep_NoTaper_Robust-0_dewarped_20241222_LST10h.fits'), 500)
    stacked, full, rows = _p2_stack(monkeypatch, run_dir)
    variant = 'I/deep/I_deep_NoTaper_Robust-0_dewarped_20241222_LST10h.fits'
    assert variant not in full and len(full) == P2_PER_BAND - 1, full
    assert rows == [('Blue', 'I deep NoTaper Robust-0', 'no image from member(s) 73MHz'),
                    ('Full', variant, 'band image(s) of Blue not stacked by this run')], rows


def test_phase2_controller_skips_use_the_carveout():
    """the controller's excluded and incomplete skips are exclusions.wideband_bands_not_formed (18 MHz alone blocks none)"""
    src = open(os.path.join(REPO, 'exopipe', 'phase2', 'phase2_controller.py'), encoding='utf-8').read()
    assert 'wideband_bands_not_formed(_excluded)' in src and 'wideband_bands_not_formed(missing)' in src
    assert '_BSUB' not in src


def test_the_product_header_says_18mhz_is_absent(tmp_path):
    """Phase 1's stack and Phase 2's Full write the carve-out HISTORY card; NSTACK counts the members stacked"""
    import numpy as np
    from astropy.io import fits
    from exopipe.phase1 import post_process_science as PPS
    from exopipe.phase2 import phase2_science_agg as PA

    def image(path):
        fits.PrimaryHDU(np.ones((4, 4), dtype='f4')).writeto(path)
        return path

    def header(path):
        with fits.open(path, memmap=False) as h:
            return h[0].header
    imgs = [image(str(tmp_path / f'{sb}.fits')) for sb in BANDS['Red'][1:]]
    out = str(tmp_path / 'Wideband_Red_I_deep_Taper_Robust-0.fits')
    assert PPS._stack_images(imgs, [1.0] * 4, out, ['Wideband Stack: Red', EX.CARVEOUT_HISTORY], center_freq_hz=30e6)
    assert [str(x) for x in header(out)['HISTORY']][-2:] == ['Wideband Stack: Red', EX.CARVEOUT_HISTORY]
    paths = {b: image(str(tmp_path / f'{b}_x.fits')) for b in ('Red', 'Green', 'Blue')}
    task = ('I/deep/x.fits', paths, {'Red': 4.0, 'Green': 5.0, 'Blue': 5.0}, {'Red': 4, 'Green': 5, 'Blue': 5},
            50e6, 22.6e6, 86.9e6, 14, str(tmp_path), (EX.CARVEOUT_HISTORY,))
    assert PA._create_one_full_product(task) is not None
    h = header(str(tmp_path / 'Full' / 'I' / 'deep' / 'Full_x.fits'))
    assert h['NSTACK'] == 14 and EX.CARVEOUT_HISTORY in [str(x) for x in h['HISTORY']], repr(h)


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
