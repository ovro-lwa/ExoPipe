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
            'I/10min/{sb}-I-Taper-10min-20241222_080500-Robust-0-image_dewarped.fits',
            'I/10min/{sb}-I-Taper-10min-20241222_081500-Robust-0-image_dewarped.fits',
            'V/10min/{sb}-V-Taper-10min-20241222_080500-Robust-0-image_dewarped.fits',
            'V/10min/{sb}-V-Taper-10min-20241222_081500-Robust-0-image_dewarped.fits')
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
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir, seen)
    assert seen['history']['Red_I_deep_Taper_Robust-0'] == 'Wideband Stack: Red (18-41 MHz), I deep Taper Robust-0'
    assert seen['history']['Full_I_deep_Taper_Robust-0'] == 'Wideband Stack: Full (18-82 MHz), I deep Taper Robust-0'
    assert seen['history']['Blue_V_10min_Taper_Robust-0_t0002'] == (
        'Wideband Stack: Blue (64-85 MHz), V 10min Taper Robust-0 t0002 (interval at 2024-12-22T08:15:00Z)')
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
    assert rows == [('Blue', 'V 10min Taper Robust-0 t0002', 'no interval t0002 (2024-12-22T08:15:00Z) image from member(s) 82MHz'),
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
                    ('Blue', 'V 10min Taper Robust-0 t0002', 'no image of the interval (2024-12-22T08:10:00Z) from member(s) 82MHz'),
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
    # the HISTORY band label states the span stacked
    for name, history in seen['history'].items():
        label, band = history[0] if isinstance(history, list) else history, name.split('_')[0]
        want = {'Red': 'Red without 18 MHz (23-41 MHz), ', 'Full': 'Full without 18 MHz (23-82 MHz), ',
                'Green': 'Green (41-64 MHz), ', 'Blue': 'Blue (64-85 MHz), '}[band]
        assert label.startswith('Wideband Stack: ' + want), (name, label)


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


# 1b. Phase 1: 10-minute intervals matched by time --------------------------------------------------------------------------
def test_a_member_without_its_first_interval_blocks_only_interval_1(tmp_path, monkeypatch):
    """46 MHz has no I 10-minute image at 08:05: Green's interval 1 is not formed, and the record names interval 1 and
    46 MHz; interval 2 is stacked from every member's 08:15 image"""
    run_dir = _p1_run_dir(tmp_path, without=(('46MHz', P1_FILES[5]),))
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    gone = {'Green_I_10min_Taper_Robust-0_t0001'}
    assert set(stacked) == _formed(BANDS) - gone, sorted(set(stacked) ^ (_formed(BANDS) - gone))
    assert rows == [('Green', 'I 10min Taper Robust-0 t0001',
                     'no interval t0001 (2024-12-22T08:05:00Z) image from member(s) 46MHz')], rows
    t2 = stacked['Green_I_10min_Taper_Robust-0_t0002']
    assert sorted(p.split(os.sep)[-4] for p in t2) == sorted(BANDS['Green']) and all('20241222_081500' in p for p in t2), t2


def test_a_member_whose_intervals_span_a_shorter_time_is_never_stacked_into_the_others(tmp_path, monkeypatch):
    """six I 10-minute images per Blue member, 10 minutes apart from 08:05; 69 MHz's six are 8 minutes apart (08:05 to
    08:45): only the intervals at 08:05 and 08:45 hold an image of every member; 69 MHz's others are never stacked with the
    other members' images of a different time"""
    import datetime as dt
    blue = BANDS['Blue']
    run_dir = _p1_run_dir(tmp_path, without=tuple((sb, P1_FILES[k]) for sb in blue for k in (5, 6)))
    for sb in blue:
        for k in range(6):
            stamp = (dt.datetime(2024, 12, 22, 8, 5) + dt.timedelta(minutes=(8 if sb == '69MHz' else 10) * k)).strftime(
                '%Y%m%d_%H%M%S')
            _touch(os.path.join(run_dir, sb, 'I', '10min', f'{sb}-I-Taper-10min-{stamp}-Robust-0-image_dewarped.fits'))
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    # the time clusters, in minutes after 08:05: 0 (all), 8 (69), 10 (others), 16 (69), 20 (others), 24 (69), 30 (others),
    # 32 (69), 40 (all), 50 (others)
    blue_i = {n: imgs for n, imgs in stacked.items() if n.startswith('Blue_I_10min')}
    assert sorted(blue_i) == ['Blue_I_10min_Taper_Robust-0_t0001', 'Blue_I_10min_Taper_Robust-0_t0009'], sorted(blue_i)
    for name, imgs in blue_i.items():
        assert sorted(p.split(os.sep)[-4] for p in imgs) == sorted(blue), (name, imgs)
        assert len({EX.interval_time_s(p) for p in imgs}) == 1, (name, imgs)
    assert len(rows) == 8 and all(b == 'Blue' and p.startswith('I 10min Taper Robust-0 t') for b, p, _ in rows), rows
    for _, product, why in rows:
        k = int(product[-4:])
        assert why.split('member(s) ')[1].split() == (['69MHz'] if k in (3, 5, 7, 10) else
                                                      ['64MHz', '73MHz', '78MHz', '82MHz']), (product, why)


def test_phase2_full_pairs_the_bands_10min_images_by_time(tmp_path, monkeypatch):
    """18 MHz has an extra 10-minute interval at 07:50, before every member's 08:00 and 08:10. The run's intervals are t0001
    (07:50), t0002 (08:00) and t0003 (08:10) in every band and in Full: Red's t0001 is not formed (18 MHz alone), Green and
    Blue have no t0001 (the tag is unused there, nothing renumbered), and Full pairs the three bands' images of the same
    time under that time's tag"""
    from exopipe.phase2 import phase2_science_agg as PA
    run_dir = _p2_run_dir(tmp_path)
    extra = [r.replace('20241222_080000', '20241222_075000') for r in _p2_files('18MHz') if '20241222_080000' in r]
    for rel in extra:
        _touch(os.path.join(run_dir, '18MHz', rel))
    seen = {}
    stacked, full, rows = _p2_stack(monkeypatch, run_dir, seen=seen)
    assert rows and all(b == 'Red' and why == 'no image of the interval (2024-12-22T07:50:00Z) from member(s) 23MHz 27MHz '
                                               '32MHz 36MHz' for b, _, why in rows), rows
    tenmin = [t for t in seen['tasks'] if '/10min/' in t[0]]
    assert len(full) == P2_PER_BAND and len(tenmin) == 2 * len(extra), (len(full), len(tenmin), full)   # 08:00, 08:10
    for task in tenmin:
        times = {b: EX.utc_label(PA._INTERVAL_TIME[os.path.normpath(p)]) for b, p in task[1].items()}
        tag = task[0][-10:-5]
        want = {'t0002': '2024-12-22T08:00:00Z', 't0003': '2024-12-22T08:10:00Z'}[tag]
        assert set(times) == {'Red', 'Green', 'Blue'} and set(times.values()) == {want}, (task[0], times)
        assert all(p.endswith(f'_{tag}.fits') for p in task[1].values()), task     # one tag in every band and Full
    assert all(r[1].endswith(' t0001') for r in rows), rows


def test_i_and_v_interval_tags_mean_the_same_time_with_an_i_only_interval(tmp_path, monkeypatch):
    """46 MHz has an I 10-minute image at 07:55 and no V image of that interval. The run's intervals (every admitted member's
    I and V times together) are t0001 07:55, t0002 08:05 and t0003 08:15 in I, V and every band: Green's I t0001 is not
    formed (46 MHz alone), no band has a V t0001, and the photometry's I/V pairing by tag (t0002 with t0002, t0003 with
    t0003) pairs the same times in every band"""
    run_dir = _p1_run_dir(tmp_path)
    _touch(os.path.join(run_dir, '46MHz', 'I', '10min', '46MHz-I-Taper-10min-20241222_075500-Robust-0-image_dewarped.fits'))
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    assert rows == [('Green', 'I 10min Taper Robust-0 t0001',
                     'no interval t0001 (2024-12-22T07:55:00Z) image from member(s) 41MHz 50MHz 55MHz 59MHz')], rows
    tenmin = {n: imgs for n, imgs in stacked.items() if '_10min_' in n}
    assert sorted({n[-5:] for n in tenmin}) == ['t0002', 't0003'], sorted(tenmin)
    for band in ('Red', 'Green', 'Blue'):
        for tag, when in (('t0002', '20241222_080500'), ('t0003', '20241222_081500')):
            i_imgs, v_imgs = (tenmin[f'{band}_{pol}_10min_Taper_Robust-0_{tag}'] for pol in ('I', 'V'))
            assert all(when in p for p in i_imgs + v_imgs), (band, tag, i_imgs, v_imgs)
            assert sorted(p.split(os.sep)[-4] for p in i_imgs) == sorted(BANDS[band]), (band, tag, i_imgs)


def test_phase2_i_and_v_interval_tags_mean_the_same_time_with_an_i_only_interval(tmp_path, monkeypatch):
    """Phase 2: 46 MHz has I 10-minute images at 07:50 and no V image of that interval: every band's I and V images and
    Full's carry the run's tags (t0001 07:50, t0002 08:00, t0003 08:10), so each tag is one time in I, V and every band"""
    import re
    from exopipe.phase2 import phase2_science_agg as PA
    run_dir = _p2_run_dir(tmp_path)
    extra = [r.replace('20241222_080000', '20241222_075000') for r in _p2_files('46MHz')
             if '20241222_080000' in r and r.startswith('I/')]
    assert extra
    for rel in extra:
        _touch(os.path.join(run_dir, '46MHz', rel))
    seen = {}
    stacked, full, rows = _p2_stack(monkeypatch, run_dir, seen=seen)
    assert rows and all(b == 'Green' and p.startswith('I 10min') and p.endswith(' t0001') for b, p, _ in rows), rows
    times = {}
    for path, t in PA._INTERVAL_TIME.items():
        m = re.match(r'(Red|Green|Blue)_([IV])_10min_.*_(t\d{4})\.fits$', os.path.basename(path))
        times.setdefault((m.group(1), m.group(3)), set()).add((m.group(2), EX.utc_label(t)))
    assert sorted({tag for _, tag in times}) == ['t0002', 't0003'], sorted(times)
    for (band, tag), got in times.items():
        want = {'t0002': '2024-12-22T08:00:00Z', 't0003': '2024-12-22T08:10:00Z'}[tag]
        assert {t for _, t in got} == {want} and {pol for pol, _ in got} == {'I', 'V'}, (band, tag, got)
    for task in [t for t in seen['tasks'] if '/10min/' in t[0]]:
        assert all(p.endswith(task[0][-10:]) for p in task[1].values()), task


# 1c. an earlier aggregation's products are never reused ---------------------------------------------------------------------
def _p1_aggregate(monkeypatch, run_dir, text, photometry=None):
    """main's steps in order: supersede the earlier aggregation, the records, stacking (each product written with text),
    photometry ({path under Wideband/: content} written after stacking, as the target photometry and the transient search
    would), the archive step (its shared trees under the test's LUSTRE_ARCHIVE_DIR, three levels above run_dir) and the
    record of the quarantined products not formed again"""
    from exopipe.common import pipeline_config
    from exopipe.phase1 import post_process_science as PPS
    monkeypatch.setattr(pipeline_config, 'LUSTRE_ARCHIVE_DIR', os.path.dirname(os.path.dirname(os.path.dirname(run_dir))))

    def stack(img_list, weights, out_path, history, center_freq_hz=None):
        _touch(out_path, text=text)
        return True
    monkeypatch.setattr(PPS, 'get_inner_rms', lambda p: 0.01)
    monkeypatch.setattr(PPS, '_stack_images', stack)
    monkeypatch.setattr(PPS, '_make_3color_png', lambda *a, **k: None)
    monkeypatch.setattr(PPS, 'trans_tools', None)
    PPS.supersede_earlier_aggregation(run_dir)
    refused = PPS.record_refused_subbands(run_dir)
    missing = PPS.record_missing_subbands(run_dir, refused)
    PPS.run_wideband_stacking(run_dir, None, refused, missing)
    for rel, content in (photometry or {}).items():
        _touch(os.path.join(run_dir, 'Wideband', rel), text=content)
    PPS.archive_wideband_products(run_dir)
    PPS.record_superseded_not_formed(run_dir)
    return PPS


def test_a_re_aggregation_never_reuses_an_earlier_aggregations_products(tmp_path, monkeypatch):
    """the night is aggregated, then 46 MHz is refused and the night aggregated again: Green and Full are not formed, and
    neither the run directory (read by the photometry and the archive step) nor its archive band directories keep the
    earlier Green or Full products. They are in a quarantine Run beside the run (<lst>/<date>/Quarantine_superseded_<UTC>/
    Run_test/, the run's relative layout), with one sha256 manifest at its top level, and named in the not-formed record"""
    import hashlib
    run_dir = _p1_run_dir(tmp_path)
    _p1_aggregate(monkeypatch, run_dir, 'aggregation 1')
    assert open(os.path.join(run_dir, '41_64MHz', 'Wideband_Green_I_deep_Taper_Robust-0.fits')).read() == 'aggregation 1'
    date_dir = os.path.dirname(run_dir)
    assert os.listdir(date_dir) == ['Run_test']                          # nothing earlier to quarantine the first time
    _touch(os.path.join(run_dir, '46MHz', EX.REFUSAL_RECORD), 2000,
           json.dumps(dict(status='refused', step='hot-baseline step', reason='test', time_utc='2025-11-01T12:00:00Z')))
    _p1_aggregate(monkeypatch, run_dir, 'aggregation 2')
    wb = os.listdir(os.path.join(run_dir, 'Wideband'))
    assert not any(n.startswith(('Wideband_Green_', 'Wideband_Full_')) for n in wb), sorted(wb)
    assert {n[:-5] for n in wb if n.endswith('.fits')} == {f'Wideband_{n}' for n in _formed(('Red', 'Blue'), full=False)}
    assert not [d for d in os.listdir(run_dir) if 'superseded' in d.lower()], os.listdir(run_dir)
    qruns = [d for d in os.listdir(date_dir) if d != 'Run_test']
    assert len(qruns) == 1 and qruns[0].startswith('Quarantine_superseded_'), qruns
    qrun = os.path.join(date_dir, qruns[0])
    assert sorted(os.listdir(qrun)) == [EX.SUPERSEDED_MANIFEST, 'Run_test'], os.listdir(qrun)
    assert 'Wideband_Green_I_deep_Taper_Robust-0.fits' in os.listdir(os.path.join(qrun, 'Run_test', 'Wideband'))
    manifest = _csv(os.path.join(qrun, EX.SUPERSEDED_MANIFEST))
    for m in manifest:                                   # every file moved: its relative path kept, its sha256 recorded
        assert m['moved_to'] == os.path.join(qrun, 'Run_test', os.path.relpath(m['path'], run_dir)), m
        assert m['sha256'] == hashlib.sha256(open(m['moved_to'], 'rb').read()).hexdigest(), m
    for m in [m for m in manifest if m['path'].endswith('.fits')]:                 # the products (stub content)
        assert open(m['moved_to']).read() == 'aggregation 1' and m['size_bytes'] == '13', m
        assert m['sha256'] == hashlib.sha256(b'aggregation 1').hexdigest(), m
        assert m['reason'].startswith('superseded at the start of the science aggregation of '), m
    want_rows = set()
    for freq, band, names in (('41_64MHz', 'Green', P1_BAND), ('18_85MHz', 'Full', P1_FULL)):
        band_dir = os.path.join(run_dir, freq)
        assert os.listdir(band_dir) == [], os.listdir(band_dir)
        archived = sorted(m['path'] for m in manifest if os.path.dirname(m['path']) == band_dir)
        assert archived == sorted(os.path.join(band_dir, f'Wideband_{band}_{n}.fits') for n in names), archived
        assert all(not os.path.exists(p) for p in archived)
        want_rows |= {(band, p) for p in archived}
    red = os.path.join(run_dir, '18_41MHz', 'Wideband_Red_I_deep_Taper_Robust-0.fits')
    assert open(red).read() == 'aggregation 2'                    # formed again: replaced, the earlier one quarantined
    assert os.path.join(red) in {m['path'] for m in manifest}
    rows = _csv(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv'))
    named = {(r['band'], r['product']) for r in rows if r['product'].startswith(run_dir)}
    assert named == want_rows, sorted(named ^ want_rows)
    for r in rows:
        if r['product'].startswith(run_dir):
            moved = r['reason'].split('quarantined to ')[1].split(' (sha256')[0]
            assert open(moved).read() == 'aggregation 1' and moved.startswith(qrun + os.sep), r
            assert r['reason'].endswith(f"in {os.path.join(qrun, EX.SUPERSEDED_MANIFEST)})"), r


def test_a_re_aggregation_quarantines_this_runs_earlier_shared_copies_by_exact_path(tmp_path, monkeypatch):
    """the archive step's shared copies (<LUSTRE_ARCHIVE_DIR>/samples, /detections): after 46 MHz is refused, this run's
    earlier Green copies are found by the archive step's own naming (never a scan of the shared trees). A copy still
    byte-identical to this run's earlier product moves into the quarantine Run under shared/ (manifest row); one written
    since by another run is not moved and is named as a candidate; copies written again, and other targets' files, stay"""
    import hashlib
    root = str(tmp_path / 'lustre')
    run_dir = _p1_run_dir(tmp_path)
    first = {'samples/10pc/J1/J1_Green_deep_I.fits': 'agg1 green deep', 'samples/10pc/J1/J1_Green_10min_t0001_I.fits':
             'agg1 green t0001', 'samples/10pc/J1/J1_Red_deep_I.fits': 'agg1 red deep',
             'samples/10pc/J1/J1_photometry.csv': 'agg1 csv',
             'detections/transients/I/J0123+45/J0123+45_Green_candidate.png': 'agg1 green candidate'}
    _p1_aggregate(monkeypatch, run_dir, 'aggregation 1', photometry=first)
    green = os.path.join(root, 'samples', '10pc', 'J1', '41_64MHz')
    cand = os.path.join(root, 'detections', 'transients', 'I', '01', 'J0123+45', '41_64MHz', 'J0123+45_Green_candidate.png')
    assert sorted(os.listdir(green)) == ['J1_Green_10min_t0001_I.fits', 'J1_Green_deep_I.fits', 'J1_photometry.csv']
    assert open(cand).read() == 'agg1 green candidate'
    _touch(os.path.join(green, 'J1_Green_10min_t0001_I.fits'), text='another run of this hour')    # rewritten since
    other = os.path.join(root, 'samples', '10pc', 'J9', '41_64MHz', 'J9_Green_deep_I.fits')
    _touch(other, text='another target')
    _touch(os.path.join(run_dir, '46MHz', EX.REFUSAL_RECORD), 2000,
           json.dumps(dict(status='refused', step='hot-baseline step', reason='test', time_utc='2025-11-01T12:00:00Z')))
    second = {'samples/10pc/J1/J1_Red_deep_I.fits': 'agg2 red deep', 'samples/10pc/J1/J1_photometry.csv': 'agg2 csv'}
    _p1_aggregate(monkeypatch, run_dir, 'aggregation 2', photometry=second)
    qrun = [os.path.join(os.path.dirname(run_dir), d) for d in os.listdir(os.path.dirname(run_dir)) if d != 'Run_test'][0]
    shared_q = os.path.join(qrun, 'shared')
    manifest = {m['path']: m for m in _csv(os.path.join(qrun, EX.SUPERSEDED_MANIFEST))}
    for path, content in ((os.path.join(green, 'J1_Green_deep_I.fits'), 'agg1 green deep'), (cand, 'agg1 green candidate')):
        assert not os.path.exists(path), path
        m = manifest[path]
        assert m['moved_to'] == os.path.join(shared_q, os.path.relpath(path, root)), m
        assert open(m['moved_to']).read() == content and m['sha256'] == hashlib.sha256(content.encode()).hexdigest(), m
    assert open(os.path.join(green, 'J1_Green_10min_t0001_I.fits')).read() == 'another run of this hour'
    assert open(os.path.join(green, 'J1_photometry.csv')).read() == 'agg2 csv'                   # written again
    assert open(os.path.join(root, 'samples', '10pc', 'J1', '18_41MHz', 'J1_Red_deep_I.fits')).read() == 'agg2 red deep'
    assert open(other).read() == 'another target'
    rows = [(r['band'], r['product'], r['reason']) for r in _csv(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv'))]
    shared_rows = [r for r in rows if not r[1].startswith(run_dir)
                   and r[1] not in ('every product',) and not r[1].startswith(('I ', 'V '))]
    assert [(b, p) for b, p, _ in shared_rows] == [('Green', os.path.join(green, 'J1_Green_10min_t0001_I.fits')),
                                                   ('Green', '2 shared copies')], shared_rows
    assert 'not moved' in shared_rows[0][2] and hashlib.sha256(b'agg1 green t0001').hexdigest() in shared_rows[0][2]
    assert f"quarantined to {shared_q} (sha256 in {os.path.join(qrun, EX.SUPERSEDED_MANIFEST)})" in shared_rows[1][2]


def test_phase2_a_reused_run_label_never_reuses_earlier_band_products(tmp_path, monkeypatch):
    """Phase 2 reruns with the same run label: Green and Full are not formed now; the earlier run's band directories are
    moved aside (sha256 manifest) before formation, so the photometry and the searches find no Green or Full"""
    import hashlib
    import logging
    from exopipe.phase2 import phase2_controller as PC
    from exopipe.phase2 import phase2_science_agg as PA
    work = str(tmp_path / 'phase2' / '10h' / '2024-12-22' / 'Science_test')
    for b in ('Red', 'Green', 'Full'):
        _touch(os.path.join(work, b, 'I', 'deep', f'{b}_I_deep_Taper_Robust-0.fits'), text='earlier run')
    calls = []

    def stack(wd, skip_bands=()):
        calls.append(set(skip_bands))
        _touch(os.path.join(wd, 'Red', 'I', 'deep', 'Red_I_deep_Taper_Robust-0.fits'), text='this run')
    monkeypatch.setattr(PA, 'run_wideband_stacking', stack)
    monkeypatch.setattr(PA, 'archive_wideband_products', lambda wd: None)
    PC.run_wideband_formation(work, logging.getLogger('test_wideband_every_member'), skip_wideband={'Green', 'Full'})
    assert calls == [{'Green', 'Full'}]
    assert sorted(d for d in os.listdir(work) if not d.startswith('superseded_')) == ['QA', 'Red'], os.listdir(work)
    assert open(os.path.join(work, 'Red', 'I', 'deep', 'Red_I_deep_Taper_Robust-0.fits')).read() == 'this run'
    quarantine = [d for d in os.listdir(work) if d.startswith('superseded_')]
    assert len(quarantine) == 1
    manifest = _csv(os.path.join(work, quarantine[0], EX.SUPERSEDED_MANIFEST))
    assert sorted(m['path'] for m in manifest) == sorted(
        os.path.join(work, b, 'I', 'deep', f'{b}_I_deep_Taper_Robust-0.fits') for b in ('Red', 'Green', 'Full'))
    assert all(m['sha256'] == hashlib.sha256(b'earlier run').hexdigest() and open(m['moved_to']).read() == 'earlier run'
               for m in manifest), manifest
    # the photometry's and the searches' band scan ({work_dir}/{band}) finds only this run's Red
    assert [b for b in ('Red', 'Green', 'Blue', 'Full') if os.path.isdir(os.path.join(work, b))] == ['Red']


# 1d. attempt tracking ------------------------------------------------------------------------------------------------------
def test_a_member_whose_latest_attempt_did_not_complete_is_not_stacked(tmp_path, monkeypatch):
    """46 MHz holds an earlier attempt's images (attempt A completed), but its latest attempt B did not complete; 50 MHz
    completed its latest attempt C; the others are from before attempt tracking (neither file): present as before"""
    run_dir = _p1_run_dir(tmp_path)
    for sb, a, c in (('46MHz', 'B', 'A'), ('50MHz', 'C', 'C')):
        _touch(os.path.join(run_dir, sb, EX.ATTEMPT_RECORD), text=json.dumps({'attempt_id': a}))
        _touch(os.path.join(run_dir, sb, EX.COMPLETED_RECORD), text=json.dumps({'attempt_id': c}))
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir, seen)
    want = "missing: latest attempt B did not complete; earlier attempt's images not used"
    assert set(stacked) == _formed(('Red', 'Blue'), full=False), sorted(stacked)
    assert not any('/46MHz/' in p for p in seen['rms']) and any('/50MHz/' in p for p in seen['rms']), seen['rms']
    assert [(b, p) for b, p, _ in rows] == [('Green', 'every product'), ('Full', 'every product')], rows
    assert all(f'46MHz {want}' in why for _, _, why in rows), rows
    assert [(r['subband'], r['reason']) for r in _csv(os.path.join(run_dir, 'QA', 'missing_subbands.csv'))] == [
        ('46MHz', want)]


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
