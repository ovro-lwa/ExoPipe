#!/usr/bin/env python3
"""A wideband band is formed only from EVERY one of its member subbands, never from a subset, in Phase 1's science
aggregation (post_process_science) and in Phase 2's wideband formation (phase2_science_agg), and so is Phase 2's Full. Gregg 2026-10-23: "If a subband
is missing the wideband does not get created" (and 2026-07-09: a wideband product is formed only when all of its constituent
subbands exist).

1. Phase 1: a member that crashed (no image, no refusal record) or never ran blocks its band and Full; the night record
   QA/missing_subbands.csv names each missing member with the reason "missing: no images and no refusal record" and the bands
   it blocked (a refused member stays in QA/refused_subbands.csv; a member re-imaged after a refusal, or 13 MHz, is not
   named); every member present forms every band, and QA/wideband_not_formed.csv is the header alone; a member without
   one product's image (or one 10-minute interval's) blocks that product of its band, and nothing else. Phase 1 makes no
   Full (the bands are on three pixel grids; Phase 2 regrids them), images on different grids are never stacked, and the
   driver's front end accepts the step's own records (front._command's check).
2. Phase 2: a member without a valid V deep image (its inverse-variance weight) blocks its band and Full; a member without
   one product's image or one interval's blocks that product; Full is made only from all three bands' products (a variant
   two bands have, or a band image that cannot be read, is not formed).
3. The one exception, 18 MHz (Gregg 2026-10-17: "Red can be built without 18 MHz, i.e. using just the 4 other subbands";
   "Henceforth, Full can also exist if 18 MHz is excluded"): refused, missing, or without a product's image or an interval's,
   Red forms from the other 4 members and Phase 2's Full from the other 14 (Red-without-18 + Green + Blue), no 18 MHz file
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
import time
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
# The night of the canonical-slot checks: 07h 2024-12-28, Phase 1 run Run_20260322_061536 (/lustre/pipeline/exopipe/phase1/
# 07h/2024-12-28/Run_20260322_061536, listed 2026-12-01): each of its 15 subbands has its 10-minute images at these six times
# (the file-name times: interval midpoints), and Phase 2's products of that night (/lustre/pipeline/exopipe/phase2/07h/
# 2024-12-28/Science_20260526_211628) carry t0001..t0006 for them, in this order, in Red, Green, Blue and Full, I and V (each
# product's HISTORY constituents and DATE-OBS: e.g. Red_I_10min_Taper_Robust-0_dewarped_20241228_LST07h_t0001.fits stacks the
# 082851 images, DATE-OBS 2024-12-28T08:23:53.300). The fixtures below use this night and its times.
NIGHT_LST, NIGHT_DATE = '07h', '2024-12-28'
NIGHT_TIMES = ('20241228_082851', '20241228_083848', '20241228_084845', '20241228_085842', '20241228_090839',
               '20241228_091836')
ARCHIVED_TAGS = {f't{k:04d}': t for k, t in enumerate(NIGHT_TIMES, 1)}


def _center(k):
    """slot k's center (UTC label) of the fixture night"""
    return EX.utc_label({j: c for j, _, c, _ in EX.interval_slots(NIGHT_LST, NIGHT_DATE)}[k])


P1_FILES = ('V/deep/{sb}-V-Taper-Deep-Robust-0-image_dewarped.fits',
            'I/deep/{sb}-I-Taper-Deep-Robust-0-image_dewarped.fits',
            'I/deep/{sb}-I-Taper-Deep-Robust-0.75-image_dewarped.fits',
            'I/deep/{sb}-I-NoTaper-Deep-Robust-0-image_dewarped.fits',
            'I/deep/{sb}-I-NoTaper-Deep-Robust-0.75-image_dewarped.fits',
            'I/10min/{sb}-I-Taper-10min-20241228_082851-Robust-0-image_dewarped.fits',
            'I/10min/{sb}-I-Taper-10min-20241228_083848-Robust-0-image_dewarped.fits',
            'V/10min/{sb}-V-Taper-10min-20241228_082851-Robust-0-image_dewarped.fits',
            'V/10min/{sb}-V-Taper-10min-20241228_083848-Robust-0-image_dewarped.fits')
P1_BAND = ('I_deep_Taper_Robust-0', 'I_10min_Taper_Robust-0_t0001', 'I_10min_Taper_Robust-0_t0002', 'V_deep_Taper_Robust-0',
           'V_10min_Taper_Robust-0_t0001', 'V_10min_Taper_Robust-0_t0002', 'I_deep_NoTaper_Robust-0',
           'I_deep_NoTaper_Robust-0.75', 'I_deep_Taper_Robust-0.75')


def _p1_run_dir(tmp_path, without=()):
    """A Phase 1 run directory with every member's products; without: (subband, file pattern) pairs not made."""
    run_dir = str(tmp_path / 'lustre' / NIGHT_LST / NIGHT_DATE / 'Run_test')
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


def _formed(bands):
    """the names of Phase 1's products of the bands (Full is Phase 2's)"""
    return {f'{b}_{p}' for b in bands for p in P1_BAND}


def test_every_member_present_forms_every_band(tmp_path, monkeypatch):
    run_dir = _p1_run_dir(tmp_path)
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir, seen)
    assert seen['history']['Red_I_deep_Taper_Robust-0'] == 'Wideband Stack: Red (18-41 MHz), I deep Taper Robust-0'
    assert seen['history']['Blue_V_10min_Taper_Robust-0_t0002'] == (
        f'Wideband Stack: Blue (64-85 MHz), V 10min Taper Robust-0 t0002 (slot 2 of LST 07h on 2024-12-28, centered '
        f'{_center(2)})')
    assert set(stacked) == _formed(BANDS), sorted(set(stacked) ^ _formed(BANDS))
    for name, imgs in stacked.items():
        assert sorted(p.split(os.sep)[-4] for p in imgs) == sorted(BANDS[name.split('_')[0]]), (name, imgs)
    assert rows == [] and PPS.WIDEBAND_NOT_FORMED == []
    assert open(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv')).read().strip() == 'band,product,reason'
    assert _csv(os.path.join(run_dir, 'QA', 'missing_subbands.csv')) == [] and PPS.MISSING_SUBBANDS == {}


def test_a_crashed_member_blocks_its_band_and_full(tmp_path, monkeypatch):
    """50 MHz crashed (exit 1: its directory holds a log, no image and no refusal record); 55 MHz never ran (no directory)"""
    run_dir = _p1_run_dir(tmp_path, without=(('50MHz', '*'), ('55MHz', '*')))
    _touch(os.path.join(run_dir, '50MHz', 'process_subband.log'), text='Traceback (most recent call last):\n')
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    assert set(stacked) == _formed(('Red', 'Blue')), sorted(stacked)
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
    gone = {'Blue_I_deep_NoTaper_Robust-0', 'Blue_V_10min_Taper_Robust-0_t0002'}
    assert set(stacked) == _formed(BANDS) - gone, sorted(set(stacked) ^ (_formed(BANDS) - gone))
    assert rows == [('Blue', 'V 10min Taper Robust-0 t0002', f'no interval t0002 ({_center(2)}) image from member(s) 82MHz'),
                    ('Blue', 'I deep NoTaper Robust-0', 'no image from member(s) 73MHz')], rows


def test_the_aggregation_records_missing_members_before_stacking():
    """read from the syntax tree of post_process_science's __main__ block"""
    import ast
    src = open(os.path.join(REPO, 'exopipe', 'phase1', 'post_process_science.py'), encoding='utf-8').read()
    main = [n for n in ast.parse(src).body if isinstance(n, ast.If) and 'name' in ast.dump(n.test)][-1]
    calls = [ast.dump(s.value) for s in main.body if isinstance(s, (ast.Expr, ast.Assign)) and isinstance(s.value, ast.Call)]
    want = ['record_missing_subbands(args.run_dir, refused)',
            'run_wideband_stacking(args.run_dir, None if args.skip_science else args.catalog, refused, missing)']
    pos = [calls.index(ast.dump(ast.parse(w, mode='eval').body)) for w in want]
    assert pos == sorted(pos), want


STACKS = ['supersede', 'refused', 'stop', 'missing', 'stacking', 'archive', 'not_formed', 'gather', 'email']


@pytest.mark.parametrize('flags, steps, catalog', [
    ((), STACKS[:4] + ['flux', 'stacking', 'solar', 'targets'] + STACKS[5:], 'c.csv'),
    (('--skip_science',), STACKS, None)])
def test_skip_science_leaves_only_the_stacks_the_archive_and_the_report(tmp_path, monkeypatch, flags, steps, catalog):
    """post_process_science's __main__ block itself, each step it calls recorded instead of run"""
    import ast
    from exopipe.phase1 import post_process_science as PPS
    path = os.path.join(REPO, 'exopipe', 'phase1', 'post_process_science.py')
    body = ast.parse(open(path, encoding='utf-8').read()).body
    main = [n for n in body if isinstance(n, ast.If) and 'name' in ast.dump(n.test)][-1]
    ran, got = [], {}

    def step(name, result=None):
        return lambda *a, **k: ran.append(name) or got.update({name: a}) or result
    ns = dict(vars(PPS), __name__='__main__', OUTPUT_CAT_DIR=str(tmp_path / 'catalogs'),
              supersede_earlier_aggregation=step('supersede'), record_refused_subbands=step('refused', {'18MHz': 'r'}),
              stop_if_every_subband_refused=step('stop'), record_missing_subbands=step('missing', {'23MHz': 'm'}),
              run_flux_check=step('flux'), run_wideband_stacking=step('stacking'),
              solar_system_cutout=types.SimpleNamespace(process_wideband_solar_system=step('solar')),
              run_wideband_target_photometry=step('targets'), archive_wideband_products=step('archive'),
              record_superseded_not_formed=step('not_formed'), gather_detections=step('gather'), send_email_report=step('email'))
    monkeypatch.setattr(sys, 'argv', ['post_process_science', '--run_dir', str(tmp_path), '--catalog', 'c.csv', *flags])
    before = list(PPS.logger.handlers)
    try:
        exec(compile(ast.Module(body=[main], type_ignores=[]), path, 'exec'), ns)
    finally:
        for h in [h for h in PPS.logger.handlers if h not in before]:
            PPS.logger.removeHandler(h)
            h.close()
    assert ran == steps, ran
    assert got['stacking'] == (str(tmp_path), catalog, {'18MHz': 'r'}, {'23MHz': 'm'}), got['stacking']
    assert got['gather'] == (str(tmp_path), {'18MHz': 'r', '23MHz': 'm'}), got['gather']
    assert ns['SEARCHED'] is ('--skip_science' not in flags)


@pytest.mark.parametrize('searched', [True, False])
def test_the_report_says_nothing_was_found_only_after_a_search(tmp_path, monkeypatch, searched):
    from exopipe.phase1 import post_process_science as PPS
    for k, v in {'DEFER_EMAIL': True, 'SEARCHED': searched, 'EMAIL_REPORT_LINES': [], 'ATTACHMENT_FILES': [], 'SECRETS_FILE': 'none',
                 'REFUSED_SUBBANDS': {}, 'MISSING_SUBBANDS': {}, 'WIDEBAND_NOT_FORMED': [], 'WIDEBAND_CARVEOUT': []}.items():
        monkeypatch.setattr(PPS, k, v)
    (tmp_path / 'QA').mkdir()
    PPS.send_email_report(str(tmp_path))
    html = json.load(open(tmp_path / 'QA' / PPS.DEFERRED_EMAIL_FILE))['html']
    assert ('No significant detections found' in html) is searched and ('are not searched' in html) is not searched, html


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
                out.append(f'{pol}/10min/{sb}-{pol}-Taper-Robust-0-{NIGHT_TIMES[k]}-image{pb}_dewarped.fits')
    return out


def _p2_run_dir(tmp_path, without=()):
    run_dir = str(tmp_path / 'phase2' / NIGHT_LST / NIGHT_DATE / 'Run_test')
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


def _p2_stack(monkeypatch, run_dir, skip_bands=(), seen=None, curve=lambda path: 'fixed'):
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
    monkeypatch.setattr(PA.xy_curve, 'of_file', curve)              # the files are empty
    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', _Pool)
    PA._10min_accumulator.clear()
    PA.run_wideband_stacking(run_dir, skip_bands=set(skip_bands))
    rows = [(r['band'], r['product'], r['reason'])
            for r in _csv(os.path.join(run_dir, 'QA', '2024-12-28_07h_wideband_not_formed.csv'))]
    seen['carveout'] = [(r['band'], r['product'], r['reason'])
                        for r in _csv(os.path.join(run_dir, 'QA', '2024-12-28_07h_wideband_carveout.csv'))]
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
                                             ('82MHz', 'V/10min/82MHz-V-Taper-Robust-0-20241228_083848-image_dewarped')))
    stacked, full, rows = _p2_stack(monkeypatch, run_dir)
    assert len(stacked) == 3 * P2_PER_BAND - 2 and len(full) == P2_PER_BAND - 2, (len(stacked), len(full))
    gone = {'Blue_I_deep_NoTaper_Robust-0_dewarped_20241228_LST07h.fits',
            'Blue_V_10min_Taper_Robust-0_dewarped_20241228_LST07h_t0002.fits'}
    assert not gone & set(stacked), sorted(gone & set(stacked))
    # 73 MHz's Briggs -0.75 NoTaper image never stands in for its missing Briggs 0 one
    for name, imgs in stacked.items():
        if '_Robust-0_' in name:
            assert not any('Robust-0.75' in os.path.basename(p) for p in imgs), (name, imgs)
    assert rows == [('Blue', 'I deep NoTaper Robust-0', 'no image from member(s) 73MHz'),
                    ('Blue', 'V 10min Taper Robust-0 t0002', f'no image of the interval ({_center(2)}) from member(s) 82MHz'),
                    ('Full', 'I/deep/I_deep_NoTaper_Robust-0_dewarped_20241228_LST07h.fits',
                     'no such product of band(s) Blue'),
                    ('Full', 'V/10min/V_10min_Taper_Robust-0_dewarped_20241228_LST07h_t0002.fits',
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


def test_a_refused_18mhz_leaves_red_from_4(tmp_path, monkeypatch):
    """18 MHz refused: its REFUSED.json is newer than its images, which an earlier attempt left in place"""
    run_dir = _p1_run_dir(tmp_path)
    _touch(os.path.join(run_dir, '18MHz', EX.REFUSAL_RECORD), 2000,
           json.dumps(dict(status='refused', step='hot-baseline step', reason='test', time_utc='2025-11-01T12:00:00Z')))
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir, seen)
    assert set(stacked) == _formed(BANDS) and rows == [], (sorted(set(stacked) ^ _formed(BANDS)), rows)
    for name, imgs in stacked.items():
        band = name.split('_')[0]
        want = BANDS[band][1:] if band == 'Red' else BANDS[band]
        assert sorted(p.split(os.sep)[-4] for p in imgs) == sorted(want), (name, imgs)
        assert _carved(seen['history'][name]) == (band == 'Red'), (name, seen['history'][name])
    assert seen['rms'] and not any('18MHz' in p for p in seen['rms'])     # not even read for its weight
    assert seen['carveout'] == [('Red', n.replace('_', ' '), R18) for n in P1_BAND], seen['carveout']
    assert [(r['subband'], r['bands_not_formed']) for r in _csv(os.path.join(run_dir, 'QA', 'refused_subbands.csv'))] == [
        ('18MHz', '')]
    # the HISTORY band label states the span stacked
    for name, history in seen['history'].items():
        label, band = history[0] if isinstance(history, list) else history, name.split('_')[0]
        want = {'Red': 'Red without 18 MHz (23-41 MHz), ', 'Green': 'Green (41-64 MHz), ', 'Blue': 'Blue (64-85 MHz), '}[band]
        assert label.startswith('Wideband Stack: ' + want), (name, label)


def test_18mhz_and_another_red_member_missing_block_red_and_full(tmp_path, monkeypatch):
    run_dir = _p1_run_dir(tmp_path, without=(('18MHz', '*'), ('23MHz', '*')))
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir, seen)
    assert set(stacked) == _formed(('Green', 'Blue')), sorted(stacked)
    assert [(b, p) for b, p, _ in rows] == [('Red', 'every product'), ('Full', 'every product')], rows
    assert all(f'23MHz {MISSING}' in why for _, _, why in rows) and seen['carveout'] == [], (rows, seen['carveout'])
    assert [(r['subband'], r['bands_not_formed']) for r in _csv(os.path.join(run_dir, 'QA', 'missing_subbands.csv'))] == [
        ('18MHz', ''), ('23MHz', 'Full;Red')]


def test_a_missing_23mhz_blocks_red_with_18mhz_present(tmp_path, monkeypatch):
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, _p1_run_dir(tmp_path, without=(('23MHz', '*'),)), seen)
    assert set(stacked) == _formed(('Green', 'Blue')), sorted(stacked)
    assert [(b, p) for b, p, _ in rows] == [('Red', 'every product'), ('Full', 'every product')], rows
    assert seen['carveout'] == []


def test_18mhz_without_one_product_or_interval_leaves_that_product_without_it(tmp_path, monkeypatch):
    """18 MHz has no I deep NoTaper Briggs 0 image and no second V 10-minute interval: those products of Red form
    without it; every other product holds it"""
    run_dir = _p1_run_dir(tmp_path, without=(('18MHz', P1_FILES[3]), ('18MHz', P1_FILES[8])))
    seen = {}
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir, seen)
    carved = {'Red_I_deep_NoTaper_Robust-0', 'Red_V_10min_Taper_Robust-0_t0002'}
    assert set(stacked) == _formed(BANDS) and rows == [], (sorted(set(stacked) ^ _formed(BANDS)), rows)
    for name, imgs in stacked.items():
        band = name.split('_')[0]
        want = [sb for sb in BANDS[band] if sb != '18MHz' or name not in carved]
        assert sorted(p.split(os.sep)[-4] for p in imgs) == sorted(want), (name, imgs)
        assert _carved(seen['history'][name]) == (name in carved), name
    assert seen['carveout'] == [('Red', 'V 10min Taper Robust-0 t0002', R18), ('Red', 'I deep NoTaper Robust-0', R18)], seen['carveout']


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
                                             ('18MHz', 'V/10min/18MHz-V-Taper-Robust-0-20241228_083848-image_dewarped')))
    seen = {}
    stacked, full, rows = _p2_stack(monkeypatch, run_dir, seen=seen)
    assert rows == [] and len(stacked) == 3 * P2_PER_BAND and len(full) == P2_PER_BAND, (rows, len(stacked), len(full))
    carved = {'Red_I_deep_NoTaper_Robust-0_dewarped_20241228_LST07h.fits',
              'Red_V_10min_Taper_Robust-0_dewarped_20241228_LST07h_t0002.fits'}
    for name, imgs in stacked.items():
        members = [p.split(os.sep)[-4] for p in imgs]
        assert ('18MHz' in members) == (name.startswith('Red_') and name not in carved), (name, imgs)
        assert _carved(seen['history'][name]) == (name in carved), name
        if name in carved:     # 18 MHz's Briggs -0.75 image never stands in for its missing Briggs 0 one
            assert not any('Robust-0.75' in os.path.basename(p) for p in imgs), (name, imgs)
    v14 = {'I/deep/I_deep_NoTaper_Robust-0_dewarped_20241228_LST07h.fits',
           'V/10min/V_10min_Taper_Robust-0_dewarped_20241228_LST07h_t0002.fits'}
    for task in seen['tasks']:
        assert (task[7], task[9]) == ((14, (EX.CARVEOUT_HISTORY,)) if task[0] in v14 else (15, ())), task[0]
    assert seen['carveout'] == [('Red', 'I deep NoTaper Robust-0', R18), ('Red', 'V 10min Taper Robust-0 t0002', R18)] + [
        ('Full', v, R18) for v in sorted(v14)], seen['carveout']


def test_phase2_full_never_takes_an_earlier_attempts_band_image(tmp_path, monkeypatch):
    """73 MHz has no I deep NoTaper Briggs 0 image, so Blue's is not formed; an earlier attempt's Blue image of that product,
    left in the run directory, never stands in for it in Full"""
    run_dir = _p2_run_dir(tmp_path, without=(('73MHz', 'I/deep/73MHz-I-NoTaper-Robust-0-image_dewarped'),))
    _touch(os.path.join(run_dir, 'Blue', 'I', 'deep', 'Blue_I_deep_NoTaper_Robust-0_dewarped_20241228_LST07h.fits'), 500)
    stacked, full, rows = _p2_stack(monkeypatch, run_dir)
    variant = 'I/deep/I_deep_NoTaper_Robust-0_dewarped_20241228_LST07h.fits'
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


UNTAPERED = ['I-Deep-NoTaper-Robust-0', 'I-Deep-NoTaper-Robust-0.75']
T0 = time.time()          # the start of the wideband step of _front_wideband_check
GRID_SHRINK = 20          # the images of _p1_grid_run are this much smaller than the archived ones (1508, 2358, 3122 pixels)


def _p1_grid_run(tmp_path, refused=(), other_grid=None):
    """A Phase 1 run directory whose 15 subbands hold noise images on their own grids (image_grid.GRID, even sizes as wsclean
    writes them, GRID_SHRINK times smaller); refused: subbands with a REFUSED.json newer than their images; other_grid:
    {subband: the subband whose grid it is on}"""
    import numpy as np
    from astropy.io import fits
    from exopipe.phase1 import image_grid
    run_dir = _p1_run_dir(tmp_path)
    for k, sb in enumerate(ALL):
        npix = image_grid.GRID[(other_grid or {}).get(sb, sb)][0]
        n = (npix + npix % 2) // GRID_SHRINK
        noise = np.random.RandomState(k).normal(0, 0.01, (n, n)).astype('f4')
        for pat in P1_FILES:
            path = os.path.join(run_dir, sb, pat.format(sb=sb))
            fits.PrimaryHDU(noise).writeto(path, overwrite=True)
            os.utime(path, (1000, 1000))
        if sb in refused:
            _touch(os.path.join(run_dir, sb, EX.REFUSAL_RECORD), 2000,
                   json.dumps(dict(status='refused', step='hot-baseline step', reason='test', time_utc='2025-11-01T12:00:00Z')))
    return run_dir


def _p1_real_step(monkeypatch, run_dir):
    """main's record-writing steps with nothing of them replaced: the records, the noise weights, the stacks and the deferred
    email. Returns ({product name}, rows of QA/wideband_not_formed.csv)"""
    from exopipe.phase1 import post_process_science as PPS
    monkeypatch.setattr(PPS, 'trans_tools', None)
    monkeypatch.setattr(PPS, 'SECRETS_FILE', os.path.join(run_dir, 'no_secrets.json'))
    monkeypatch.setattr(PPS, 'DEFER_EMAIL', True)
    refused = PPS.record_refused_subbands(run_dir)
    PPS.run_wideband_stacking(run_dir, None, refused, PPS.record_missing_subbands(run_dir, refused))
    PPS.send_email_report(run_dir)
    made = {f[len('Wideband_'):-len('.fits')] for f in os.listdir(os.path.join(run_dir, 'Wideband')) if f.endswith('.fits')}
    return made, [(r['band'], r['product'], r['reason'])
                  for r in _csv(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv'))]


def _front_wideband_check(run_dir):
    """The driver's front end's own judgment (front._command's check) of a wideband step that exited 0 with these records"""
    from exopipe.phase3.core import front
    root = os.path.dirname(os.path.dirname(os.path.dirname(run_dir)))
    spec = dict(epoch=f'{NIGHT_LST}_{NIGHT_DATE}', lst=NIGHT_LST, date=NIGHT_DATE, run_label=os.path.basename(run_dir),
                entry='wideband', subbands=list(ALL), python=sys.executable, pkg_root=REPO, roots={'phase1': root},
                wideband={'program': ['exopipe/phase1/post_process_science.py'], 'flags': []})
    assert front.phase1_run_dir(spec) == run_dir
    return front._command(spec, 'wb', T0)[2](0)


@pytest.mark.parametrize('refused,not_formed', [((), []), (('46MHz',), ['Full', 'Green']), (('18MHz',), [])])
def test_the_front_end_accepts_the_real_steps_records(tmp_path, monkeypatch, refused, not_formed):
    """15 subbands on their three grids: the hour is done, and only an absent required member leaves bands not formed, Full
    with them. Before: Phase 1 tried a Full across the three grids, recorded it as not formed on every hour, and the front
    end called every hour without a refused subband an error"""
    run_dir = _p1_grid_run(tmp_path, refused)
    made, rows = _p1_real_step(monkeypatch, run_dir)
    assert made == _formed([b for b in BANDS if b not in not_formed]), sorted(made)
    assert sorted((b, p) for b, p, _ in rows) == [(b, 'every product') for b in not_formed], rows
    status, why, out = _front_wideband_check(run_dir)
    assert (status, why, out['bands_not_formed']) == ('done', None, not_formed), (status, why, out)


@pytest.mark.parametrize('sb,products,named', [('82MHz', UNTAPERED, ['Blue']), ('82MHz', UNTAPERED[:1], ['Blue']), ('18MHz', UNTAPERED, []), ('82MHz', None, ['Blue'])])
def test_an_untapered_image_that_the_recipe_refused_leaves_only_its_product_out(tmp_path, monkeypatch, sb, products, named):
    """The subband is done with its tapered images (engine_gate); the wideband step names the product, and the front end accepts exactly
    that. None: the same images are gone without a word in COMPLETED.json"""
    from exopipe.phase1 import engine_gate
    assert set(UNTAPERED) == set(engine_gate.UNTAPERED)
    run_dir = _p1_grid_run(tmp_path)
    for name in products or UNTAPERED:
        os.remove(os.path.join(run_dir, sb, f'I/deep/{sb}-I-NoTaper-Deep-{name.split("NoTaper-")[1]}-image_dewarped.fits'))
    record = {'recipe_refused': {p: 'CLEAN diverged' for p in products} if products else {}}
    _touch(os.path.join(run_dir, sb, EX.COMPLETED_RECORD), 2000, json.dumps(record))
    made, rows = _p1_real_step(monkeypatch, run_dir)
    lost = [f'Blue I deep NoTaper {n.split("NoTaper-")[1]}' for n in products or UNTAPERED] if named else []
    assert sorted(f'{b} {p}' for b, p, _ in rows) == sorted(lost) and made == _formed(BANDS) - {x.replace(' ', '_') for x in lost}, rows
    status, why, out = _front_wideband_check(run_dir)
    if products is None:
        assert status == 'error' and "names ['Blue'] not formed" in why, why
    else:
        assert (status, why, out['bands_not_formed'], sorted(out['products_not_formed'])) == ('done', None, [], sorted(lost)), (status, why, out)


@pytest.mark.parametrize('case', ['all', 'one member', 'another member', 'outside', 'no image'])
def test_two_images_in_one_slot_do_not_fail_the_hour(tmp_path, case):
    """LST 01h of 2027-01-01 had 311 of its 359 sets: six intervals of 8.7 minutes, two of them in slot 3 in every subband. The front
    end gave the hour up. Now: done, with the products named; any other reason for a 10-minute product not formed is still an error"""
    run_dir = _p1_grid_run(tmp_path)
    made = 'I 10min Taper Robust-0'
    why = {'outside': 'outside every window: mid-time 2027-01-01T02:10:00Z is in no window'}.get(
        case, 'slot collision: mid-time 2027-01-01T02:31:53Z; 2 images of 23MHz in slot 3; none of them is admitted')
    members = ['23MHz'] if case != 'all' else ['18MHz', '23MHz', '27MHz', '32MHz', '36MHz']
    rows = [('Red', os.path.join(run_dir, sb, 'I/10min', f'{sb}-I-Taper-10min-20270101_02{t}-image.fits'),
             f'{made}: in no 10-minute slot, not stacked: {why}') for sb in members for t in ('3153', '4035')]
    gap = {'one member': '23MHz', 'another member': '23MHz 27MHz'}.get(case)
    if gap:
        rows.append(('Red', f'{made} t0003', f'no interval t0003 (2027-01-01T02:36:00Z) image from member(s) {gap}'))
    if case == 'no image':
        rows = [('Red', made, 'no image from member(s) 23MHz')]
    for name in ('refused_subbands.csv', 'missing_subbands.csv'):
        _touch(os.path.join(run_dir, 'QA', name), 2000, 'subband,reason,bands_not_formed\n')
    EX.write_wideband_not_formed(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv'), rows)
    from exopipe.phase3.core import front
    for name in front.WIDEBAND_RECORDS:
        p = os.path.join(run_dir, 'QA', name)
        if not os.path.exists(p):
            _touch(p, 2000, 'band,product,reason\n')
        os.utime(p, (T0 + 2000, T0 + 2000))
    status, reason, out = _front_wideband_check(run_dir)
    if case in ('all', 'one member'):
        assert (status, reason, out['bands_not_formed']) == ('done', None, []), (status, reason, out)
        assert out['products_not_formed'][0].startswith(f'Red {made}: two images in one 10-minute slot'), out
        assert len(out['products_not_formed']) == (2 if gap else 1), out
    else:
        assert status == 'error' and "names ['Red'] not formed" in reason, (status, reason)


def test_images_on_different_grids_are_never_stacked(tmp_path, monkeypatch):
    """36 MHz on the grid of 41 MHz: no Red product is formed from the other four under a header naming all five; each is
    recorded, and the front end calls the step an error, since no member of Red was refused"""
    from exopipe.phase1 import post_process_science as PPS
    run_dir = _p1_grid_run(tmp_path, other_grid={'36MHz': '41MHz'})
    made, rows = _p1_real_step(monkeypatch, run_dir)
    assert made == _formed(('Green', 'Blue')), sorted(made)
    assert sorted(rows) == sorted(('Red', p.replace('_', ' '), PPS.STACK_FAILED) for p in P1_BAND), rows
    status, why, _ = _front_wideband_check(run_dir)
    assert status == 'error' and "names ['Red'] not formed" in why, (status, why)


# 1b. 10-minute intervals are the canonical slots of the LST hour --------------------------------------------------------------
def _p1_tenmin(stacked):
    """{(band, pol, tag): the set of name times of the images stacked} of Phase 1's 10-minute products"""
    out = {}
    for name, imgs in stacked.items():
        if '_10min_' in name:
            band, pol = name.split('_')[:2]
            out[(band, pol, name[-5:])] = {EX.utc_label(EX.interval_time_s(p)) for p in imgs}
    return out


def _shift(path, seconds):
    """the name of a 10-minute image with its time moved by seconds"""
    import datetime as dt
    t = EX.interval_time_s(path)
    new = dt.datetime.utcfromtimestamp(t + seconds).strftime('%Y%m%d_%H%M%S')
    return path.replace(dt.datetime.utcfromtimestamp(t).strftime('%Y%m%d_%H%M%S'), new)


def test_canonical_slots_reproduce_the_archived_tags_of_07h_2024_12_28(tmp_path, monkeypatch):
    """must hold: the real archived names of 07h 2024-12-28 (all 15 subbands at the six times 08:28:51 ... 09:18:36:
    Run_20260322_061536's I/10min kinds, listed 2026-12-01; its V/10min is empty; and Science_20260526_211628's I and V
    10-minute kinds) fall in slots 1..6 of LST 07h on 2024-12-28, in time order, each inside its window, 3 to 10 s before its center; and both
    stackers, given every member's images at those times, form t0001..t0006 in every band (and Phase 2's Full) from exactly
    the times the archived products of that night carry under those tags"""
    from exopipe.phase2 import phase2_science_agg as PA
    real = ([f'{sb}-I-Taper-10min-{t}-{kind}.fits' for sb in ALL for t in NIGHT_TIMES
             for kind in ('dirty', 'image', 'image.pbcorr', 'model', 'psf', 'residual')]
            + [f'{sb}-{pol}-Taper-602s-Robust-0-{t}-{kind}' for sb in ALL for pol in ('I', 'V') for t in NIGHT_TIMES
               for kind in ('image.fits', 'image_dewarped.fits', 'image.pbcorr.fits', 'image.pbcorr_dewarped.fits')])
    assert len(real) == 15 * 6 * (6 + 8)
    slots = EX.interval_slots(NIGHT_LST, NIGHT_DATE)
    kinds = {}
    for n in real:                                         # each stacker slots one kind at a time (one image per member)
        kinds.setdefault(n.split('-', 1)[1].replace(n[n.index('2024'):n.index('2024') + 15], 'T'), []).append(n)
    assert len(kinds) == 6 + 2 * 4 and all(len(v) == 15 * 6 for v in kinds.values()), sorted(kinds)
    for kind, names in sorted(kinds.items()):
        by_k, centers, outside = EX.slots_of_paths(names, NIGHT_LST, NIGHT_DATE)
        assert outside == [] and sorted(by_k) == [1, 2, 3, 4, 5, 6], (kind, outside, sorted(by_k))
        for k, paths in by_k.items():
            assert {EX.interval_time_s(p) for p in paths} == {EX.interval_time_s(ARCHIVED_TAGS[f't{k:04d}'])}, k
            assert sorted(p.split('-')[0] for p in paths) == sorted(ALL), (kind, k)
            assert EX.slot_containing(EX.interval_time_s(ARCHIVED_TAGS[f't{k:04d}']), slots)[0] == k, k
            assert -11 < EX.interval_time_s(ARCHIVED_TAGS[f't{k:04d}']) - centers[k] < -3, k      # 3 to 10 s before
    # Phase 1's stacker, every member's I and V images at the six times
    run_dir = _p1_run_dir(tmp_path)
    for sb in ALL:
        for pol in ('I', 'V'):
            for t in NIGHT_TIMES[2:]:
                _touch(os.path.join(run_dir, sb, pol, '10min', f'{sb}-{pol}-Taper-10min-{t}-Robust-0-image_dewarped.fits'))
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    got = _p1_tenmin(stacked)
    want = {(b, pol, tag): {EX.utc_label(EX.interval_time_s(t))} for b in BANDS for pol in ('I', 'V')
            for tag, t in ARCHIVED_TAGS.items()}
    assert got == want and rows == [], (sorted(set(got) ^ set(want)), rows)
    # Phase 2's band stacks and Full, every member's I and V images (and their PB-corrected twins) at the six times
    run2 = _p2_run_dir(tmp_path)
    for sb in ALL:
        for rel in _p2_files(sb):
            if NIGHT_TIMES[0] in rel:
                for t in NIGHT_TIMES[2:]:
                    _touch(os.path.join(run2, sb, rel.replace(NIGHT_TIMES[0], t)))
    seen = {}
    _, full, rows2 = _p2_stack(monkeypatch, run2, seen=seen)
    assert rows2 == [], rows2
    slots = {(os.path.basename(p).split('_')[0], os.path.basename(p).split('_')[1], f't{k:04d}')
             for p, k in PA._INTERVAL_SLOT.items()}
    assert slots == {(b, pol, tag) for b in BANDS for pol in ('I', 'V') for tag in ARCHIVED_TAGS}, sorted(slots)
    for p, k in PA._INTERVAL_SLOT.items():
        assert p.endswith(f'_t{k:04d}.fits') and abs(PA._INTERVAL_TIME[p] - EX.interval_time_s(NIGHT_TIMES[k - 1])) <= 60, p
    tenmin = [t for t in seen['tasks'] if '/10min/' in t[0]]
    assert sorted({t[0][-10:-5] for t in tenmin}) == sorted(ARCHIVED_TAGS), sorted({t[0][-10:-5] for t in tenmin})
    for task in tenmin:
        assert all(p.endswith(task[0][-10:]) for p in task[1].values()), task    # Full pairs one tag of every band


def test_the_slots_of_an_lst_hour_from_astropy_at_the_site(monkeypatch):
    """LST 07h begins on 2024-12-28 at 08:23:55 UTC at OVRO-LWA (pipeline_config.OVRO_LOC; astropy's mean sidereal time,
    no IERS download): six windows of 3590.17/6 s; a date holding the hour twice (21h on 2024-12-03: 00:03:51 and
    23:59:55) gives both, and a run whose images fall in both is not stacked; a label or date that is not one gives no
    slot (each image recorded)"""
    import datetime as dt
    (t0,) = EX.lst_hour_starts('07h', '2024-12-28')
    assert abs(t0 - dt.datetime(2024, 12, 28, 8, 23, 55, 148000, tzinfo=dt.timezone.utc).timestamp()) < 1.0, EX.utc_label(t0)
    slots = EX.interval_slots('07h', '2024-12-28')
    assert [s[0] for s in slots] == [1, 2, 3, 4, 5, 6] and slots[0][1] == t0
    assert all(abs((e - b) - 3590.17 / 6) < 1e-6 and abs(c - (b + e) / 2) < 1e-6 for _, b, c, e in slots)
    twice = EX.lst_hour_starts('21h', '2024-12-03')
    assert [EX.utc_label(t) for t in twice] == ['2024-12-03T00:03:51Z', '2024-12-03T23:59:55Z'], twice
    early, late = (f'x-I-Taper-10min-{dt.datetime.utcfromtimestamp(t + 299):%Y%m%d_%H%M%S}-image.fits' for t in twice)
    assert EX.slots_of_paths([early], '21h', '2024-12-03')[0] == {1: [early]}
    assert EX.slots_of_paths([late], '21h', '2024-12-03')[0] == {1: [late]}
    by_k, centers, outside = EX.slots_of_paths([early, late], '21h', '2024-12-03')
    assert by_k == {} and centers == {} and [p for p, _ in outside] == [early, late], outside
    assert all(why.startswith('both occurrences: ') and 'both occurrences of LST 21h on 2024-12-03' in why
               for _, why in outside), outside
    for lst, date in (('unknown', '2024-12-28'), ('24h', '2024-12-28'), ('07h', 'unknown')):
        by_k, _, outside = EX.slots_of_paths([ARCHIVED_TAGS['t0001']], lst, date)
        assert by_k == {} and outside[0][1].startswith('no slots: mid-time 2024-12-28T08:28:51Z; the run has no 10-minute '
                                                       'slots ('), outside
    assert EX.slots_of_paths(['x-image.fits'], '07h', '2024-12-28')[2] == [
        ('x-image.fits', 'no time: no interval time (YYYYMMDD_HHMMSS) in its name')]


def test_a_member_without_its_first_interval_blocks_only_interval_1(tmp_path, monkeypatch):
    """46 MHz has no I 10-minute image at 08:28:51 (slot 1): Green's t0001 is not formed, and the record names slot 1 and
    46 MHz; t0002 is stacked from every member's 08:38:48 image"""
    run_dir = _p1_run_dir(tmp_path, without=(('46MHz', P1_FILES[5]),))
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    gone = {'Green_I_10min_Taper_Robust-0_t0001'}
    assert set(stacked) == _formed(BANDS) - gone, sorted(set(stacked) ^ (_formed(BANDS) - gone))
    assert rows == [('Green', 'I 10min Taper Robust-0 t0001',
                     f'no interval t0001 ({_center(1)}) image from member(s) 46MHz')], rows
    t2 = stacked['Green_I_10min_Taper_Robust-0_t0002']
    assert sorted(p.split(os.sep)[-4] for p in t2) == sorted(BANDS['Green']) and all('20241228_083848' in p for p in t2), t2


def _fits(path, date_obs):
    """a small FITS image at path whose DATE-OBS is date_obs (the interval's first timestep, as WSClean writes it)"""
    import numpy as np
    from astropy.io import fits
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h = fits.Header()
    h['DATE-OBS'] = date_obs
    fits.PrimaryHDU(data=np.zeros((2, 2), dtype=np.float32), header=h).writeto(path, overwrite=True)


def _iso(t):
    import datetime as dt
    return dt.datetime.utcfromtimestamp(t).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-5]


def test_the_41mhz_names_of_00h_2025_09_03_are_admitted_to_slots_1_to_6():
    """a short hour (Run_20260726_221621, 41 MHz, listed 2026-12-01): its six I 10-minute images are 565 to 591 s long (2 x
    (name time - DATE-OBS)), their midpoints 15 to 114 s before the slot centers; each is inside its own window, so all six
    are admitted, to slots 1..6 in time order (the 60 s rule of round 3 refused slots 4 to 6)"""
    times = ('20250903_090651', '20250903_091630', '20250903_092608', '20250903_093547', '20250903_094525',
             '20250903_095504')
    names = [f'41MHz-I-Taper-10min-{t}-image.fits' for t in times]
    by_k, centers, outside = EX.slots_of_paths(names, '00h', '2025-09-03')
    assert outside == [] and by_k == {k: [n] for k, n in enumerate(names, 1)}, (by_k, outside)
    before = [round(centers[k] - EX.interval_time_s(n)) for k, n in enumerate(names, 1)]
    assert before == [15, 34, 54, 74, 94, 114], before
    assert sum(1 for b in before if b > 60) == 3                            # refused by round 3's rule


def test_a_midpoint_on_a_window_boundary_belongs_to_the_window_it_starts(monkeypatch):
    """window k is [start, end): a mid-time exactly on the boundary of slots 1 and 2 is in slot 2, one exactly at the hour
    start is in slot 1, one exactly at the hour's end is outside every window (the slots replaced by whole-second windows
    of 600 s from 1970-01-01T00:16:40, so names can sit exactly on them)"""
    slots = [(k, 1000.0 + 600 * (k - 1), 1000.0 + 600 * (k - 0.5), 1000.0 + 600 * k) for k in range(1, 7)]
    assert EX.slot_containing(1000.0, slots)[0] == 1 and EX.slot_containing(1599.999, slots)[0] == 1
    assert EX.slot_containing(1600.0, slots)[0] == 2 and EX.slot_containing(4599.999, slots)[0] == 6
    assert EX.slot_containing(4600.0, slots) is None and EX.slot_containing(999.999, slots) is None
    real = EX.interval_slots(NIGHT_LST, NIGHT_DATE)
    for k in range(1, 6):                                         # the real windows: each boundary starts the next slot
        assert real[k - 1][3] == real[k][1] and EX.slot_containing(real[k][1], real)[0] == k + 1
    monkeypatch.setattr(EX, 'interval_slots', lambda lst, date: slots)
    names = {t: f'23MHz-I-Taper-10min-19700101_{t}-image.fits' for t in ('001640', '002640', '011640')}  # 1000, 1600, 4600 s
    by_k, _, outside = EX.slots_of_paths(list(names.values()), NIGHT_LST, NIGHT_DATE)
    assert by_k == {1: [names['001640']], 2: [names['002640']]}, by_k
    assert [p for p, _ in outside] == [names['011640']] and outside[0][1].startswith('outside every window: '), outside


def test_a_48_minute_hour_whose_midpoints_collide_refuses_both_images(tmp_path, monkeypatch):
    """69 MHz holds only the last 48 minutes of the hour: six 8-minute intervals, midpoints 16, 24, 32, 40, 48 and 56 minutes
    after the hour's start. Two midpoints (40 and 48 minutes) fall in slot 5: both are refused (a slot collision), none
    chosen, and recorded. 69 MHz is admitted to slots 2, 3, 4 and 6, so Blue forms t0002, t0003, t0004 and t0006, and not
    t0001 (no 69 MHz image) or t0005 (its two images refused). The slot record lists every Blue I image with its slot or
    why none and its interval length (2 x (name time - DATE-OBS)): 480 s for 69 MHz's, admitted like full ones (no minimum)"""
    import datetime as dt
    blue = BANDS['Blue']
    run_dir = _p1_run_dir(tmp_path, without=tuple((sb, P1_FILES[k]) for sb in blue for k in (5, 6)))
    (t0,) = EX.lst_hour_starts(NIGHT_LST, NIGHT_DATE)
    mine = {}
    for sb in blue:
        for k in range(6):
            mid = t0 + (16 + 8 * k) * 60 if sb == '69MHz' else EX.interval_time_s(NIGHT_TIMES[k])
            name = dt.datetime.utcfromtimestamp(mid).strftime('%Y%m%d_%H%M%S')
            path = os.path.join(run_dir, sb, 'I', '10min', f'{sb}-I-Taper-10min-{name}-Robust-0-image_dewarped.fits')
            _fits(path, _iso(EX.interval_time_s(path) - (240 if sb == '69MHz' else 299)))
            if sb == '69MHz':
                mine[16 + 8 * k] = path
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    blue_i = sorted(n for n in stacked if n.startswith('Blue_I_10min'))
    assert blue_i == [f'Blue_I_10min_Taper_Robust-0_t000{k}' for k in (2, 3, 4, 6)], blue_i
    for n in blue_i:
        assert sorted(p.split(os.sep)[-4] for p in stacked[n]) == sorted(blue), n
    collided = {p: why for b, p, why in rows if p.startswith(run_dir)}
    assert sorted(collided) == sorted([mine[40], mine[48]]), sorted(collided)
    assert all(why.startswith('I 10min Taper Robust-0: in no 10-minute slot, not stacked: slot collision: mid-time ')
               and '2 images of 69MHz in slot 5 of LST 07h on 2024-12-28' in why for why in collided.values()), collided
    missing = sorted(p for b, p, _ in rows if b == 'Blue' and not p.startswith(run_dir))
    assert missing == ['I 10min Taper Robust-0 t0001', 'I 10min Taper Robust-0 t0005'], missing
    rec = _csv(os.path.join(run_dir, 'QA', 'tenmin_slots.csv'))
    assert list(rec[0]) == list(EX.TENMIN_SLOT_FIELDS)
    by_image = {r['image']: r for r in rec if r['band'] == 'Blue' and r['product'] == 'I 10min Taper Robust-0'}
    assert len(by_image) == 5 * 6, len(by_image)
    assert [(by_image[mine[m]]['slot'], by_image[mine[m]]['tag'], by_image[mine[m]]['status'])
            for m in (16, 24, 32, 40, 48, 56)] == [('2', 't0002', 'admitted'), ('3', 't0003', 'admitted'),
                                                   ('4', 't0004', 'admitted'), ('', '', 'refused: slot collision'),
                                                   ('', '', 'refused: slot collision'), ('6', 't0006', 'admitted')]
    assert {by_image[p]['interval_s'] for p in mine.values()} == {'480.0'}, [by_image[p]['interval_s'] for p in mine.values()]
    assert {r['interval_s'] for p, r in by_image.items() if '/69MHz/' not in p} == {'598.0'}
    assert all(r['member'] == p.split(os.sep)[-4] and r['mid_time_utc'] == EX.utc_label(EX.interval_time_s(p))
               for p, r in by_image.items())
    assert {r['band'] for r in rec} == {'Red', 'Green', 'Blue'}           # every band's 10-minute images are recorded
    unread = [r for r in rec if r['band'] != 'Blue']
    assert unread and all(r['interval_s'].startswith('(DATE-OBS not read: ') for r in unread), unread[:1]   # empty stubs


def test_a_name_600_s_before_its_date_obs_is_refused_and_never_counts_toward_a_collision(tmp_path, monkeypatch):
    """73 MHz has an extra I image named 08:37:48, inside slot 2's window beside its real slot-2 image, whose DATE-OBS is
    600 s after that name time: its name time is not after DATE-OBS (inconsistent time metadata), so it is refused before
    any slot, recorded with both times, never stacked, and not counted toward a collision. The real slot-2 image is
    admitted, and every band forms every slot from exactly the images of the same run without the extra image."""
    base_dir = _p1_run_dir(tmp_path / 'base')
    _, base, base_rows = _p1_stack(monkeypatch, base_dir)
    run_dir = _p1_run_dir(tmp_path)
    bad = os.path.join(run_dir, '73MHz', 'I', '10min', '73MHz-I-Taper-10min-20241228_083748-Robust-0-image_dewarped.fits')
    t = EX.interval_time_s(bad)
    _fits(bad, _iso(t + 600))
    by_k, _, outside = EX.slots_of_paths([bad], NIGHT_LST, NIGHT_DATE)
    why = (f'name time not after DATE-OBS: mid-time 2024-12-28T08:37:48Z is not after DATE-OBS {_iso(t + 600)} '
           f'(2 x (name time - DATE-OBS) = -1200.0 s); inconsistent time metadata')
    assert by_k == {} and outside == [(bad, why)], outside
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    assert rows == [('Blue', bad, f'I 10min Taper Robust-0: in no 10-minute slot, not stacked: {why}')], rows
    assert base_rows == []
    rel = lambda d, root: {n: sorted(os.path.relpath(p, root) for p in imgs) for n, imgs in d.items()}
    assert rel(stacked, run_dir) == rel(base, base_dir)                     # the rest of the run is unaffected
    assert set(stacked) == _formed(BANDS)
    t2 = stacked['Blue_I_10min_Taper_Robust-0_t0002']
    assert bad not in t2 and [p for p in t2 if '/73MHz/' in p] and all('20241228_083848' in p for p in t2), t2
    rec = {r['image']: r for r in _csv(os.path.join(run_dir, 'QA', 'tenmin_slots.csv'))
           if r['product'] == 'I 10min Taper Robust-0'}
    r = rec[bad]
    assert (r['band'], r['member'], r['mid_time_utc'], r['date_obs_utc'], r['interval_s'], r['slot'], r['tag'],
            r['status'], r['reason']) == ('Blue', '73MHz', '2024-12-28T08:37:48Z', _iso(t + 600), '-1200.0', '', '',
                                          'refused: name time not after DATE-OBS', why), r
    real2 = [p for p in t2 if '/73MHz/' in p][0]
    assert (rec[real2]['slot'], rec[real2]['tag'], rec[real2]['status']) == ('2', 't0002', 'admitted')
    assert [p for p, x in rec.items() if x['status'] != 'admitted'] == [bad]


def test_an_image_outside_every_window_is_recorded_not_stacked(tmp_path, monkeypatch):
    """73 MHz has two extra I images, at 08:18:51 (before the hour's first window) and 09:28:36 (after its last): each is
    recorded with its mid-time and the hour's span, never stacked; every Blue slot is formed as without them"""
    run_dir = _p1_run_dir(tmp_path)
    extra = [os.path.join(run_dir, '73MHz', 'I', '10min', f'73MHz-I-Taper-10min-20241228_{t}-Robust-0-image_dewarped.fits')
             for t in ('081851', '092836')]
    for p in extra:
        _touch(p)
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    assert set(stacked) == _formed(BANDS), sorted(set(stacked) ^ _formed(BANDS))
    assert not any(p in extra for imgs in stacked.values() for p in imgs)
    (t0,) = EX.lst_hour_starts(NIGHT_LST, NIGHT_DATE)
    span = f'{EX.utc_label(t0)} to {EX.utc_label(t0 + 6 * EX.SLOT_S)}'
    assert rows == [('Blue', p, f'I 10min Taper Robust-0: in no 10-minute slot, not stacked: outside every window: mid-time '
                                f'{EX.utc_label(EX.interval_time_s(p))} is in no window of LST 07h on 2024-12-28 (its six '
                                f'windows span {span})') for p in extra], rows
    rec = {r['image']: r for r in _csv(os.path.join(run_dir, 'QA', 'tenmin_slots.csv'))}
    assert [rec[p]['status'] for p in extra] == ['refused: outside every window'] * 2


def test_an_18mhz_shifted_5_minutes_leaves_every_other_bands_tags_unchanged(tmp_path, monkeypatch):
    """every 18 MHz 10-minute image 5 minutes later than the other members' (each still inside its own window, 290 to 297 s
    after its slot's center, the window's half-width being 299 s): Green's and Blue's tags and the times under them are
    exactly those of the same night without the shift, and Red's tags are the same, its slots now holding the shifted
    18 MHz images"""
    base = _p1_tenmin(_p1_stack(monkeypatch, _p1_run_dir(tmp_path / 'a'))[1])
    run_dir = _p1_run_dir(tmp_path / 'b')
    d18 = []
    for pol in ('I', 'V'):
        d = os.path.join(run_dir, '18MHz', pol, '10min')
        for f in sorted(os.listdir(d)):
            os.rename(os.path.join(d, f), _shift(os.path.join(d, f), 300))
            d18.append(_shift(os.path.join(d, f), 300))
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    got = _p1_tenmin(stacked)
    assert {k: v for k, v in got.items() if k[0] != 'Red'} == {k: v for k, v in base.items() if k[0] != 'Red'}
    assert sorted(got) == sorted(base) and rows == [], rows                   # Red: t0001 and t0002, as before
    for (band, pol, tag), when in got.items():
        if band == 'Red':
            assert when == base[(band, pol, tag)] | {EX.utc_label(EX.interval_time_s(NIGHT_TIMES[int(tag[1:]) - 1]) + 300)}
    assert sorted(p for n, imgs in stacked.items() if '_10min_' in n for p in imgs if '/18MHz/' in p) == sorted(d18)


def test_a_re_aggregation_with_a_different_member_set_keeps_every_tag(tmp_path, monkeypatch):
    """46 MHz has an extra I image at 08:18:51, before the hour's first window. The night is aggregated with every member,
    then again with 46 MHz refused (Green not formed): Red's and Blue's tags, and the times under them, are the same both
    times (t0001 08:28:51, t0002 08:38:48); the extra image is in no slot either way (recorded)"""
    run_dir = _p1_run_dir(tmp_path)
    early = os.path.join(run_dir, '46MHz', 'I', '10min', '46MHz-I-Taper-10min-20241228_081851-Robust-0-image_dewarped.fits')
    _touch(early)
    _, stacked1, rows1 = _p1_stack(monkeypatch, run_dir)
    first = _p1_tenmin(stacked1)
    assert [(b, p) for b, p, _ in rows1] == [('Green', early)], rows1
    _touch(os.path.join(run_dir, '46MHz', EX.REFUSAL_RECORD), 2000,
           json.dumps(dict(status='refused', step='hot-baseline step', reason='test', time_utc='2025-11-01T12:00:00Z')))
    _, stacked2, rows2 = _p1_stack(monkeypatch, run_dir)
    second = _p1_tenmin(stacked2)
    assert second == {k: v for k, v in first.items() if k[0] != 'Green'}, sorted(set(first) ^ set(second))
    assert {k[2]: v for k, v in second.items()} == {'t0001': {EX.utc_label(EX.interval_time_s(NIGHT_TIMES[0]))},
                                                     't0002': {EX.utc_label(EX.interval_time_s(NIGHT_TIMES[1]))}}


def test_phase2_full_pairs_the_bands_10min_images_by_time(tmp_path, monkeypatch):
    """18 MHz has an extra 10-minute image in slot 3 (08:48:45), where no other member has one: Red's t0003 is not formed
    (18 MHz alone), Green and Blue have no t0003 (the tag is unused there, nothing renumbered), and Full pairs the three
    bands' t0001 and t0002, each of one slot"""
    from exopipe.phase2 import phase2_science_agg as PA
    run_dir = _p2_run_dir(tmp_path)
    extra = [r.replace(NIGHT_TIMES[0], NIGHT_TIMES[2]) for r in _p2_files('18MHz') if NIGHT_TIMES[0] in r]
    for rel in extra:
        _touch(os.path.join(run_dir, '18MHz', rel))
    seen = {}
    stacked, full, rows = _p2_stack(monkeypatch, run_dir, seen=seen)
    assert rows and all(b == 'Red' and why == f'no image of the interval ({_center(3)}) from member(s) 23MHz 27MHz '
                                               '32MHz 36MHz' for b, _, why in rows), rows
    tenmin = [t for t in seen['tasks'] if '/10min/' in t[0]]
    assert len(full) == P2_PER_BAND and len(tenmin) == 2 * len(extra), (len(full), len(tenmin), full)   # t0001, t0002
    for task in tenmin:
        times = {b: EX.utc_label(PA._INTERVAL_TIME[os.path.normpath(p)]) for b, p in task[1].items()}
        tag = task[0][-10:-5]
        want = {'t0001': _center(1), 't0002': _center(2)}[tag]
        assert set(times) == {'Red', 'Green', 'Blue'} and set(times.values()) == {want}, (task[0], times)
        assert all(p.endswith(f'_{tag}.fits') for p in task[1].values()), task     # one tag in every band and Full
    assert all(r[1].endswith(' t0003') for r in rows), rows
    rec = _csv(os.path.join(run_dir, 'QA', '2024-12-28_07h_tenmin_slots.csv'))   # Phase 2's slot record
    assert rec and all(r['status'] == 'admitted' for r in rec), [r for r in rec if r['status'] != 'admitted'][:2]
    assert {(r['band'], r['tag']) for r in rec if r['member'] == '18MHz'} == {('Red', 't0001'), ('Red', 't0002'),
                                                                               ('Red', 't0003')}
    assert {r['tag'] for r in rec if r['member'] != '18MHz'} == {'t0001', 't0002'}


def test_i_and_v_interval_tags_mean_the_same_time_with_an_i_only_interval(tmp_path, monkeypatch):
    """46 MHz has an I 10-minute image in slot 3 (08:48:45) and no V image there: Green's I t0003 is not formed (46 MHz
    alone), no band has a V t0003, and t0001 and t0002 hold the same times in I and V in every band (the photometry pairs a
    band's I and V 10-minute images by tag)"""
    run_dir = _p1_run_dir(tmp_path)
    _touch(os.path.join(run_dir, '46MHz', 'I', '10min', f'46MHz-I-Taper-10min-{NIGHT_TIMES[2]}-Robust-0-image_dewarped.fits'))
    PPS, stacked, rows = _p1_stack(monkeypatch, run_dir)
    assert rows == [('Green', 'I 10min Taper Robust-0 t0003',
                     f'no interval t0003 ({_center(3)}) image from member(s) 41MHz 50MHz 55MHz 59MHz')], rows
    tenmin = {n: imgs for n, imgs in stacked.items() if '_10min_' in n}
    assert sorted({n[-5:] for n in tenmin}) == ['t0001', 't0002'], sorted(tenmin)
    for band in ('Red', 'Green', 'Blue'):
        for tag, when in (('t0001', NIGHT_TIMES[0]), ('t0002', NIGHT_TIMES[1])):
            i_imgs, v_imgs = (tenmin[f'{band}_{pol}_10min_Taper_Robust-0_{tag}'] for pol in ('I', 'V'))
            assert all(when in p for p in i_imgs + v_imgs), (band, tag, i_imgs, v_imgs)
            assert sorted(p.split(os.sep)[-4] for p in i_imgs) == sorted(BANDS[band]), (band, tag, i_imgs)


def test_phase2_i_and_v_interval_tags_mean_the_same_time_with_an_i_only_interval(tmp_path, monkeypatch):
    """Phase 2: 46 MHz has I 10-minute images in slot 3 and no V image there: every band's I and V images carry the slot
    tags (t0001 and t0002 of the same times in I and V; Green's I t0003 not formed), and Full pairs one tag of every band"""
    import re
    from exopipe.phase2 import phase2_science_agg as PA
    run_dir = _p2_run_dir(tmp_path)
    extra = [r.replace(NIGHT_TIMES[0], NIGHT_TIMES[2]) for r in _p2_files('46MHz')
             if NIGHT_TIMES[0] in r and r.startswith('I/')]
    assert extra
    for rel in extra:
        _touch(os.path.join(run_dir, '46MHz', rel))
    seen = {}
    stacked, full, rows = _p2_stack(monkeypatch, run_dir, seen=seen)
    assert rows and all(b == 'Green' and p.startswith('I 10min') and p.endswith(' t0003') for b, p, _ in rows), rows
    times = {}
    for path, t in PA._INTERVAL_TIME.items():
        m = re.match(r'(Red|Green|Blue)_([IV])_10min_.*_(t\d{4})\.fits$', os.path.basename(path))
        times.setdefault((m.group(1), m.group(3)), set()).add((m.group(2), EX.utc_label(t)))
    assert sorted({tag for _, tag in times}) == ['t0001', 't0002'], sorted(times)
    for (band, tag), got in times.items():
        want = {'t0001': _center(1), 't0002': _center(2)}[tag]
        assert {t for _, t in got} == {want} and {pol for pol, _ in got} == {'I', 'V'}, (band, tag, got)
    for task in [t for t in seen['tasks'] if '/10min/' in t[0]]:
        assert all(p.endswith(task[0][-10:]) for p in task[1].values()), task


# 1c. an earlier aggregation's products are never reused ---------------------------------------------------------------------
PPS_SHARED = 'shared_candidates.csv'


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
    Run_test/, the run's relative layout), with one sha256 manifest at its top level (each file's 'moving' row, hashed,
    before its rename; its 'moved' row after), and named in the not-formed record"""
    import hashlib
    run_dir = _p1_run_dir(tmp_path)
    _p1_aggregate(monkeypatch, run_dir, 'aggregation 1')
    assert open(os.path.join(run_dir, '41_64MHz', 'Wideband_Green_I_deep_Taper_Robust-0.fits')).read() == 'aggregation 1'
    date_dir = os.path.dirname(run_dir)
    assert os.listdir(date_dir) == ['Run_test']                          # nothing earlier to quarantine the first time
    # Phase 1 made Full until 2026-12-26: a run aggregated before then holds one
    _touch(os.path.join(run_dir, '18_85MHz', 'Wideband_Full_I_deep_Taper_Robust-0.fits'), text='aggregation 1')
    _touch(os.path.join(run_dir, '46MHz', EX.REFUSAL_RECORD), 2000,
           json.dumps(dict(status='refused', step='hot-baseline step', reason='test', time_utc='2025-11-01T12:00:00Z')))
    _p1_aggregate(monkeypatch, run_dir, 'aggregation 2')
    wb = os.listdir(os.path.join(run_dir, 'Wideband'))
    assert not any(n.startswith(('Wideband_Green_', 'Wideband_Full_')) for n in wb), sorted(wb)
    assert {n[:-5] for n in wb if n.endswith('.fits')} == {f'Wideband_{n}' for n in _formed(('Red', 'Blue'))}
    assert not [d for d in os.listdir(run_dir) if 'superseded' in d.lower()], os.listdir(run_dir)
    qruns = [d for d in os.listdir(date_dir) if d != 'Run_test']
    assert len(qruns) == 1 and qruns[0].startswith('Quarantine_superseded_'), qruns
    qrun = os.path.join(date_dir, qruns[0])
    assert sorted(os.listdir(qrun)) == [EX.SUPERSEDED_MANIFEST, 'Run_test', PPS_SHARED], os.listdir(qrun)
    assert _csv(os.path.join(qrun, PPS_SHARED)) == []                         # no shared copies (no photometry here)
    assert 'Wideband_Green_I_deep_Taper_Robust-0.fits' in os.listdir(os.path.join(qrun, 'Run_test', 'Wideband'))
    every = _csv(os.path.join(qrun, EX.SUPERSEDED_MANIFEST))
    manifest = [m for m in every if m['status'] == 'moved']
    key = lambda m: (m['path'], m['moved_to'], m['size_bytes'], m['sha256'], m['reason'])
    assert len(every) == 2 * len(manifest) and all(                       # each 'moving' row precedes its 'moved' row
        [key(e) for e in every if e['status'] == 'moving'].index(key(m)) < every.index(m) for m in manifest)
    assert [key(e) for e in every if e['status'] == 'moving'] == [key(m) for m in manifest]
    for m in manifest:                                   # every file moved: its relative path kept, its sha256 recorded
        assert m['moved_to'] == os.path.join(qrun, 'Run_test', os.path.relpath(m['path'], run_dir)), m
        assert m['sha256'] == hashlib.sha256(open(m['moved_to'], 'rb').read()).hexdigest(), m
    for m in [m for m in manifest if m['path'].endswith('.fits')]:                 # the products (stub content)
        assert open(m['moved_to']).read() == 'aggregation 1' and m['size_bytes'] == '13', m
        assert m['sha256'] == hashlib.sha256(b'aggregation 1').hexdigest(), m
        assert m['reason'].startswith('superseded at the start of the science aggregation of '), m
    want_rows = set()
    for freq, band, names in (('41_64MHz', 'Green', P1_BAND), ('18_85MHz', 'Full', ('I_deep_Taper_Robust-0',))):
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


def _shared_night(tmp_path, monkeypatch):
    """aggregation 1 with photometry products under Wideband/samples and /detections (the archive step copies them into the
    shared trees under tmp_path/lustre); then another run of this hour rewrites one of those shared names, another target
    has its own file, and 46 MHz is refused. Returns (root, run_dir, green, cand, other)"""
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
    return root, run_dir, green, cand, other


def _shared_files(root):
    """{path: content} of every file under the test's shared trees (the test's own tmp tree)"""
    return {os.path.join(r, f): open(os.path.join(r, f)).read() for top in ('samples', 'detections')
            for r, _, fs in os.walk(os.path.join(root, top)) for f in fs}


def test_a_re_aggregation_records_this_runs_earlier_shared_copies_and_never_moves_them(tmp_path, monkeypatch):
    """the archive step's shared copies (<LUSTRE_ARCHIVE_DIR>/samples, /detections; names without a run label): after
    46 MHz is refused, nothing in the shared trees is moved, renamed or deleted, and the quarantine Run has no shared/ tree
    and no manifest row for a shared path. Every shared path the archive step's own naming gives for the earlier
    aggregation (never a scan of the shared trees) is listed in the quarantine Run's shared_candidates.csv with whether it
    exists, its size, mtime and sha256, and whether that sha256 equals this run's earlier product's (the same for the
    untouched Green deep copy, different for the one another run rewrote); each one not written again is named in the
    not-formed record as left in place, a candidate for removal (Gregg's decision)"""
    import hashlib
    root, run_dir, green, cand, other = _shared_night(tmp_path, monkeypatch)
    before = _shared_files(root)
    second = {'samples/10pc/J1/J1_Red_deep_I.fits': 'agg2 red deep', 'samples/10pc/J1/J1_photometry.csv': 'agg2 csv'}
    _p1_aggregate(monkeypatch, run_dir, 'aggregation 2', photometry=second)
    after = _shared_files(root)
    rewritten = {p for p in before if before[p] != after.get(p)}
    assert set(after) == set(before) and all(p.endswith(('J1_Red_deep_I.fits', 'J1_photometry.csv')) for p in rewritten), (
        sorted(set(after) ^ set(before)), sorted(rewritten))                # only the archive step's copies written again
    qrun = [os.path.join(os.path.dirname(run_dir), d) for d in os.listdir(os.path.dirname(run_dir)) if d != 'Run_test'][0]
    assert sorted(os.listdir(qrun)) == [EX.SUPERSEDED_MANIFEST, 'Run_test', PPS_SHARED], os.listdir(qrun)
    assert not any(m['path'].startswith(root + os.sep + top) for m in _csv(os.path.join(qrun, EX.SUPERSEDED_MANIFEST))
                   for top in ('samples', 'detections'))
    listed = {c['shared_path']: c for c in _csv(os.path.join(qrun, PPS_SHARED))}
    j1 = os.path.join(root, 'samples', '10pc', 'J1')
    want = ({os.path.join(j1, f, 'J1_photometry.csv') for f in ('18_41MHz', '41_64MHz', '64_85MHz', '18_85MHz')}
            | {os.path.join(green, 'J1_Green_deep_I.fits'), os.path.join(green, 'J1_Green_10min_t0001_I.fits'),
               os.path.join(j1, '18_41MHz', 'J1_Red_deep_I.fits'), cand})
    assert set(listed) == want, sorted(set(listed) ^ want)
    assert other not in listed
    sha = lambda t: hashlib.sha256(t.encode()).hexdigest()
    deep, t1 = listed[os.path.join(green, 'J1_Green_deep_I.fits')], listed[os.path.join(green, 'J1_Green_10min_t0001_I.fits')]
    assert (deep['exists'], deep['size_bytes'], deep['sha256'], deep['earlier_sha256'], deep['same_as_earlier']) == (
        'yes', '15', sha('agg1 green deep'), sha('agg1 green deep'), 'yes'), deep
    assert (t1['exists'], t1['sha256'], t1['earlier_sha256'], t1['same_as_earlier']) == (
        'yes', sha('another run of this hour'), sha('agg1 green t0001'), 'no'), t1
    assert deep['earlier_product'].startswith(os.path.join(qrun, 'Run_test', 'Wideband') + os.sep), deep
    assert deep['mtime_utc'].endswith('Z') and deep['band'] == 'Green', deep
    rows = [(r['band'], r['product'], r['reason']) for r in _csv(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv'))]
    shared_rows = {p: (b, why) for b, p, why in rows if p.startswith(root + os.sep) and not p.startswith(run_dir)}
    assert sorted(shared_rows) == sorted([os.path.join(green, 'J1_Green_10min_t0001_I.fits'),
                                          os.path.join(green, 'J1_Green_deep_I.fits'), cand]), sorted(shared_rows)
    for p, (band, why) in shared_rows.items():
        assert band == 'Green' and why.startswith('shared copy not written again by this aggregation: left in place, a '
                                                  "candidate for removal (Gregg's decision). At the supersede ("), why
        assert f"sha256 {listed[p]['sha256']};" in why and os.path.join(qrun, PPS_SHARED) in why, why
    assert 'the same as this run' in shared_rows[os.path.join(green, 'J1_Green_deep_I.fits')][1]
    assert 'differs from this run' in shared_rows[os.path.join(green, 'J1_Green_10min_t0001_I.fits')][1]


def test_a_crash_after_the_supersede_leaves_the_shared_copy_list_complete(tmp_path, monkeypatch):
    """the second aggregation stops (an exception) right after supersede_earlier_aggregation: the quarantine Run's
    shared_candidates.csv already lists every shared path of the earlier aggregation, with the values found then. A later
    change to a shared file does not change the record, which reads that list: here the record runs after the Green deep
    copy was rewritten, and still shows the sha256 found at the supersede"""
    import hashlib
    from exopipe.phase1 import post_process_science as PPS
    root, run_dir, green, cand, other = _shared_night(tmp_path, monkeypatch)

    def crash(run_dir):
        raise RuntimeError('a crash after the supersede')
    monkeypatch.setattr(PPS, 'record_refused_subbands', crash)
    with pytest.raises(RuntimeError):
        _p1_aggregate(monkeypatch, run_dir, 'aggregation 2')
    qrun = [os.path.join(os.path.dirname(run_dir), d) for d in os.listdir(os.path.dirname(run_dir)) if d != 'Run_test'][0]
    listed = {c['shared_path']: c for c in _csv(os.path.join(qrun, PPS_SHARED))}
    want = {dest for _, dest, _ in PPS.central_copies(os.path.join(qrun, 'Run_test', 'Wideband'),
                                                      os.path.join(qrun, 'Run_test', 'detections', 'wideband'), root)}
    assert len(want) == 8 and set(listed) == want, sorted(set(listed) ^ want)
    assert all(c['exists'] == 'yes' and c['sha256'] == hashlib.sha256(open(p, 'rb').read()).hexdigest()
               for p, c in listed.items()), listed
    deep = os.path.join(green, 'J1_Green_deep_I.fits')
    found = listed[deep]['sha256']
    _touch(deep, text='written after the supersede')                 # the record reads the list, not the file
    PPS.record_superseded_not_formed(run_dir)
    rows = {r['product']: r['reason'] for r in _csv(os.path.join(run_dir, 'QA', 'wideband_not_formed.csv'))}
    assert f'sha256 {found};' in rows[deep] and found == hashlib.sha256(b'agg1 green deep').hexdigest(), rows[deep]
    assert open(deep).read() == 'written after the supersede'


def test_supersede_appends_the_manifest_row_before_the_rename_and_records_a_failed_rename(tmp_path, monkeypatch):
    """exclusions.supersede: a rename that raises leaves the file where it was and the manifest with its 'moving' row (path,
    sha256, size) followed by a 'FAILED: <error>' row, and the error raised; a rename that succeeds sees its 'moving' row
    already on disk, then a 'moved' row is appended. No file is ever in quarantine without a manifest row"""
    import hashlib
    src = str(tmp_path / 'run' / 'Wideband')
    _touch(os.path.join(src, 'a.fits'), text='product a')
    _touch(os.path.join(src, 'sub', 'b.csv'), text='product b')
    qdir, manifest = str(tmp_path / 'q'), str(tmp_path / 'q' / EX.SUPERSEDED_MANIFEST)
    real, seen = os.rename, []

    def failing(a, b):
        seen.append([r['status'] for r in _csv(manifest)])
        raise PermissionError(13, 'Permission denied (test)')
    monkeypatch.setattr(os, 'rename', failing)
    with pytest.raises(PermissionError):
        EX.supersede([src], qdir, 'test', root=str(tmp_path / 'run'), manifest=manifest)
    assert seen == [['moving', 'moving']]                              # both rows on disk before the rename
    rows = _csv(manifest)
    assert [r['status'] for r in rows] == ['moving', 'moving'] + ['FAILED: [Errno 13] Permission denied (test)'] * 2, rows
    assert {r['path']: r['sha256'] for r in rows} == {
        os.path.join(src, 'a.fits'): hashlib.sha256(b'product a').hexdigest(),
        os.path.join(src, 'sub', 'b.csv'): hashlib.sha256(b'product b').hexdigest()}, rows
    assert open(os.path.join(src, 'a.fits')).read() == 'product a' and not os.path.exists(os.path.join(qdir, 'Wideband'))
    seen.clear()

    def checked(a, b):
        seen.append([r['status'] for r in _csv(manifest)])
        return real(a, b)
    monkeypatch.setattr(os, 'rename', checked)
    out = EX.supersede([src], qdir, 'test', root=str(tmp_path / 'run'), manifest=manifest)
    assert seen == [['moving', 'moving', 'FAILED: [Errno 13] Permission denied (test)',
                     'FAILED: [Errno 13] Permission denied (test)', 'moving', 'moving']], seen
    assert [r['status'] for r in _csv(manifest)][-2:] == ['moved', 'moved'] and [r['status'] for r in out] == ['moved'] * 2
    assert open(os.path.join(qdir, 'Wideband', 'a.fits')).read() == 'product a' and not os.path.exists(src)


def test_supersede_records_an_empty_directory_and_a_failed_makedirs(tmp_path, monkeypatch):
    """exclusions.supersede: an empty directory (moved alone, or empty inside a moved tree) gets its own manifest row (kind
    'dir', no size, no sha256), 'moving' before the move and 'moved' after; when making the quarantine's parent directory
    fails, every 'moving' row gets its 'FAILED: <error>' row, nothing moves, and the error is raised"""
    import hashlib
    run = str(tmp_path / 'run')
    os.makedirs(os.path.join(run, 'empty'))
    _touch(os.path.join(run, 'tree', 'a.fits'), text='a')
    os.makedirs(os.path.join(run, 'tree', 'hollow'))
    qdir, manifest = str(tmp_path / 'q'), str(tmp_path / 'q' / EX.SUPERSEDED_MANIFEST)
    out = EX.supersede([os.path.join(run, 'empty'), os.path.join(run, 'tree')], qdir, 'test', root=run, manifest=manifest)
    rows = _csv(manifest)
    assert [(os.path.relpath(r['path'], run), r['kind'], r['size_bytes'], r['sha256'], r['status']) for r in rows] == [
        ('empty', 'dir', '', '', 'moving'), ('empty', 'dir', '', '', 'moved'),
        (os.path.join('tree', 'a.fits'), 'file', '1', hashlib.sha256(b'a').hexdigest(), 'moving'),
        (os.path.join('tree', 'hollow'), 'dir', '', '', 'moving'),
        (os.path.join('tree', 'a.fits'), 'file', '1', hashlib.sha256(b'a').hexdigest(), 'moved'),
        (os.path.join('tree', 'hollow'), 'dir', '', '', 'moved')], rows
    assert [r['moved_to'] for r in out] == [os.path.join(qdir, 'empty'), os.path.join(qdir, 'tree', 'a.fits'),
                                            os.path.join(qdir, 'tree', 'hollow')]
    assert os.path.isdir(os.path.join(qdir, 'empty')) and os.path.isdir(os.path.join(qdir, 'tree', 'hollow'))
    _touch(os.path.join(run, 'deep', 'b.fits'), text='b')
    real = os.makedirs

    def failing(path, *a, **k):
        if path.startswith(str(tmp_path / 'q2')):
            raise PermissionError(13, 'Permission denied (test makedirs)')
        return real(path, *a, **k)
    monkeypatch.setattr(os, 'makedirs', failing)
    m2 = str(tmp_path / EX.SUPERSEDED_MANIFEST)
    with pytest.raises(PermissionError):
        EX.supersede([os.path.join(run, 'deep')], str(tmp_path / 'q2' / 'x'), 'test', root=run, manifest=m2)
    assert [r['status'] for r in _csv(m2)] == ['moving', 'FAILED: [Errno 13] Permission denied (test makedirs)'], _csv(m2)
    assert open(os.path.join(run, 'deep', 'b.fits')).read() == 'b' and not os.path.exists(str(tmp_path / 'q2'))


def test_two_runs_of_one_cell_superseded_in_the_same_second_keep_separate_quarantine_runs(tmp_path, monkeypatch):
    """two run labels of one cell (07h 2024-12-28), each aggregated twice; both second aggregations supersede in the same
    UTC second: each gets its own quarantine Run (Quarantine_superseded_<stamp>_<run label>), with its own manifest and its
    own shared_candidates.csv, so neither list overwrites the other"""
    from exopipe.phase1 import post_process_science as PPS
    date_dir = tmp_path / 'lustre' / NIGHT_LST / NIGHT_DATE
    runs = {}
    for label, target in (('Run_other', 'J2'), ('Run_test', 'J1')):          # Run_other made first, from a fresh Run_test
        run_dir = _p1_run_dir(tmp_path)
        if label != 'Run_test':
            os.rename(run_dir, str(date_dir / label))
            run_dir = str(date_dir / label)
        _p1_aggregate(monkeypatch, run_dir, f'{label} 1',
                      photometry={f'samples/10pc/{target}/{target}_Green_deep_I.fits': f'{label} green'})
        runs[label] = run_dir
    monkeypatch.setattr(PPS, '_utc_stamp', lambda: '20261201T030000Z')
    for label, run_dir in runs.items():
        PPS.supersede_earlier_aggregation(run_dir)
    qruns = sorted(d for d in os.listdir(str(date_dir)) if d.startswith('Quarantine_'))
    assert qruns == ['Quarantine_superseded_20261201T030000Z_Run_other', 'Quarantine_superseded_20261201T030000Z_Run_test']
    for label, target in (('Run_test', 'J1'), ('Run_other', 'J2')):
        q = str(date_dir / f'Quarantine_superseded_20261201T030000Z_{label}')
        assert sorted(os.listdir(q)) == sorted([EX.SUPERSEDED_MANIFEST, label, PPS_SHARED]), os.listdir(q)
        listed = _csv(os.path.join(q, PPS_SHARED))
        assert {os.path.basename(c['shared_path']) for c in listed} == {f'{target}_Green_deep_I.fits'}, listed
        assert all(m['path'].startswith(runs[label] + os.sep) for m in _csv(os.path.join(q, EX.SUPERSEDED_MANIFEST)))


def test_phase2_a_reused_run_label_never_reuses_earlier_band_products(tmp_path, monkeypatch):
    """Phase 2 reruns with the same run label: Green and Full are not formed now; the earlier run's band directories are
    moved aside (sha256 manifest) before formation, so the photometry and the searches find no Green or Full"""
    import hashlib
    import logging
    from exopipe.phase2 import phase2_controller as PC
    from exopipe.phase2 import phase2_science_agg as PA
    work = str(tmp_path / 'phase2' / NIGHT_LST / NIGHT_DATE / 'Science_test')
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
    every = _csv(os.path.join(work, quarantine[0], EX.SUPERSEDED_MANIFEST))
    manifest = [m for m in every if m['status'] == 'moved']
    assert [m['status'] for m in every] == ['moving', 'moved'] * 3, every         # each band directory: hashed, then moved
    assert all(every[2 * i] == dict(every[2 * i + 1], status='moving', time_utc=every[2 * i]['time_utc']) for i in range(3))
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
    assert set(stacked) == _formed(('Red', 'Blue')), sorted(stacked)
    assert not any('/46MHz/' in p for p in seen['rms']) and any('/50MHz/' in p for p in seen['rms']), seen['rms']
    assert [(b, p) for b, p, _ in rows] == [('Green', 'every product'), ('Full', 'every product')], rows
    assert all(f'46MHz {want}' in why for _, _, why in rows), rows
    assert [(r['subband'], r['reason']) for r in _csv(os.path.join(run_dir, 'QA', 'missing_subbands.csv'))] == [
        ('46MHz', want)]


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q', '-p', 'no:cacheprovider']))
