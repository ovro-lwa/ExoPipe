#!/usr/bin/env python3
"""STANDING TEST - an image finder takes the kind of image it asks for, by the whole taper token of the file name (Gregg 2026-12-27,
on filters that took every name without "NoTaper" for the tapered image: "that's a bug").

1. common/image_names.taper_kind: every name shape of the archive's one-hour, 10-minute and wideband images; a name with two
   tokens or none says nothing (None).
2. The real finders of Phase 1, 2 and 3 on small folders of empty files with all four kinds (Taper, NoTaper, Taper2, Diffuse):
   each gives the image it asks for; in a folder without that image it gives none, never another kind. The second case fails for
   every finder on the code before this change, whatever the order of the directory.
3. Two finders keep the old rule because their text is pinned (phase2/cascade_dewarp.py, phase3/core/inputs.py). For them Phase 2
   stops before its first step that looks for an image by name, and Phase 3's input resolver refuses, when a folder deep or 10min
   holds another kind of image; the message names the file.
4. The text of the co-add's finders that core/inputs.py pins is unchanged.
Data-free: casacore, casatasks, bdsf and h5py stubbed where absent; everything under pytest's tmp_path.
"""
import ast
import glob
import logging
import os
import sys
import types

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def _stub(name, **attrs):
    try:
        __import__(name)
    except ImportError:
        m = sys.modules[name] = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        if '.' in name:
            setattr(sys.modules[name.split('.')[0]], name.split('.')[1], m)


for _n in ('casacore', 'casacore.tables', 'bdsf', 'h5py'):
    _stub(_n)
_stub('casatasks', casalog=types.SimpleNamespace(setlogfile=lambda p: None), concat=None, flagdata=None, imfit=None, imstat=None)

from exopipe.common.image_names import (KINDS, OtherImageKind, of_kind, refuse_other_kinds, refuse_other_kinds_in,   # noqa: E402
                                        taper_kind)

LOG = logging.getLogger('test_image_names')
T, SB = '20250110_080234', '73MHz'


def _touch(folder, names):
    os.makedirs(folder, exist_ok=True)
    for n in names:
        open(os.path.join(folder, n), 'w').close()
    return str(folder)


def _names(paths):
    return sorted(os.path.basename(p) for p in paths)


# ---- 1. the token ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize('name, kind', [
    ('73MHz-I-Deep-Taper-Robust-0.75-image-20250110_080234.fits', 'Taper'),
    ('73MHz-I-Deep-NoTaper-Robust-0-image-20250110_080234_dewarped.fits', 'NoTaper'),
    ('73MHz-I-Deep-Taper2-Robust-0.75-image-20250110_080234.fits', 'Taper2'),
    ('73MHz-I-Deep-Diffuse-Robust+0.75-image-20250110_080234.fits', 'Diffuse'),
    ('73MHz-V-Taper-Deep-image-20250110_080234.fits', 'Taper'),
    ('73MHz-I-Taper-10min-20250110_073742-image.fits', 'Taper'),
    ('73MHz-I-Taper-3581s-Robust-0-20250110_080234-image.pbcorr_dewarped.fits', 'Taper'),
    ('73MHz-I-NoTaper-3581s-Robust-0.75-20250110_080234-image_dewarped.fits', 'NoTaper'),
    ('Wideband_Blue_I_deep_Taper_Robust-0.fits', 'Taper'),
    ('Red_I_deep_NoTaper_Robust-0.75_dewarped_20250110_LST07h.fits', 'NoTaper'),
    ('Red_I_deep_Diffuse_Robust+0.75_dewarped_20250110_LST07h.fits', 'Diffuse'),
    ('/a/NoTaper/73MHz-I-Taper-3581s-Robust-0-20250110_080234-image.fits', 'Taper'),        # the file's name, not its folder's
    ('x_Taper', 'Taper'), ('Taper-x.fits', 'Taper'),
    ('73MHz-I-Deep-Robust-0.75-image-20250110_080234.fits', None),                          # no token
    ('73MHz-I-Deep-Tapered-Robust-0.75-image.fits', None), ('73MHz-I-Deep-taper-image.fits', None), ('73MHz-I-UVTaper-image.fits', None),
    ('73MHz-I-Taper-NoTaper-image.fits', None), ('73MHz-I-Taper-Taper2-image.fits', None), ('73MHz-I-Taper-x-Taper-image.fits', None),
])
def test_the_token(name, kind):
    assert taper_kind(name) == kind


def test_of_kind_keeps_the_order_and_refuses_an_unknown_kind():
    a = ['b-Taper-1.fits', 'a-NoTaper-1.fits', 'a-Taper-1.fits', 'c-Taper2-1.fits', 'd.fits']
    assert of_kind(a) == ['b-Taper-1.fits', 'a-Taper-1.fits'] and of_kind(a, 'NoTaper') == ['a-NoTaper-1.fits']
    with pytest.raises(ValueError):
        of_kind(a, 'taper')


# ---- 2. the finders ----------------------------------------------------------------------------------------------------
def _night(root, kinds, style):
    """One subband of a night: the hour's images of ``kinds`` in I/deep, one V image, two 10-minute images per kind and Stokes.
    style 'phase1': Phase 1's names; 'phase2': the standard ones, raw and dewarped, with and without beam correction."""
    d = os.path.join(root, SB)
    for k in kinds:
        for r in ('0', '0.75'):
            if style == 'phase1':
                stems = [f'{SB}-I-Deep-{k}-Robust-{r}-image-{T}']
            else:
                stems = [f'{SB}-I-{k}-3581s-Robust-{r}-{T}-image', f'{SB}-I-{k}-3581s-Robust-{r}-{T}-image.pbcorr']
            _touch(f'{d}/I/deep', [f'{s}{e}.fits' for s in stems for e in ('', '_dewarped')])
        for s in 'IV':
            for t in ('20250110_073742', '20250110_074738'):
                stem = f'{SB}-{s}-{k}-10min-{t}-image' if style == 'phase1' else f'{SB}-{s}-{k}-597s-Robust-0-{t}-image'
                _touch(f'{d}/{s}/10min', [f'{stem}{e}.fits' for e in ('', '_dewarped')])
        stem = f'{SB}-V-{k}-Deep-image-{T}' if style == 'phase1' else f'{SB}-V-{k}-3581s-Robust-0-{T}-image'
        _touch(f'{d}/V/deep', [f'{stem}{e}.fits' for e in ('', '_dewarped')])
    return str(root)


def _process_subband_finder(root, science=None):
    """The finder inside phase1/process_subband.py's main, taken from its source. ``science``: its output folder, the subband's own
    by default; the second and the third search look in args.work_dir."""
    path = os.path.join(REPO, 'exopipe', 'phase1', 'process_subband.py')
    fn = [n for n in ast.walk(ast.parse(open(path, encoding='utf-8').read()))
          if isinstance(n, ast.FunctionDef) and n.name == 'find_transient_images']
    assert len(fn) == 1
    ns = dict(glob=glob, os=os, logger=LOG, of_kind=of_kind, science_out_dir=science or os.path.join(root, SB),
              args=types.SimpleNamespace(work_dir=os.path.join(root, SB)))
    exec(compile(ast.Module(body=fn, type_ignores=[]), path, 'exec'), ns)
    return ns['find_transient_images']


def _phase1_stacks(root, monkeypatch):
    """{product: the subband images Phase 1 would stack}, every band a single member."""
    from exopipe.phase1 import post_process_science as PPS
    got, noise = {}, []
    monkeypatch.setattr(PPS, 'get_inner_rms', lambda p: noise.append(os.path.basename(p)) or 0.01)
    monkeypatch.setattr(PPS, '_stack_images', lambda imgs, w, out, h, **k: got.setdefault(os.path.basename(out), _names(imgs)) and False)
    for name in ('_make_3color_png', '_generate_dewarp_summary'):
        monkeypatch.setattr(PPS, name, lambda *a, **k: None)
    monkeypatch.setattr(PPS, 'trans_tools', None)
    monkeypatch.setattr(PPS.phase1_exclusions, 'wideband_members', lambda band: (SB,))
    monkeypatch.setattr(PPS.phase1_exclusions, 'wideband_gaps', lambda band, have: [] if SB in have else [SB])
    PPS.run_wideband_stacking(root, None, {}, {})
    return got, noise


HOUR = f'{SB}-I-Taper-3581s-Robust-%s-{T}-image%s.fits'


def _phase2_finders():
    from exopipe.phase2 import flow_cascade_dewarp as FC, phase2_controller as CT, phase2_science_agg as SA, pipeline_utils as PU
    one = lambda f: lambda r: [p for p in [f(r)] if p]                  # noqa: E731
    d = lambda r, *a: os.path.join(r, SB, *a)                           # noqa: E731
    return {
        'flow_cascade.find_deep_image': (one(lambda r: FC.find_deep_image(r, SB)), [HOUR % ('0.75', '')]),
        'flow_cascade.find_dewarped_deep_image': (one(lambda r: FC.find_dewarped_deep_image(r, SB)), [HOUR % ('0.75', '_dewarped')]),
        'flow_cascade.find_10min_images': (lambda r: [p for p, _t in FC.find_10min_images(r, SB)],
                                           [f'{SB}-I-Taper-597s-Robust-0-{t}-image.fits' for t in ('20250110_073742', '20250110_074738')]),
        'controller._find_transient_images, hour': (lambda r: CT._find_transient_images(d(r), 'I', 'deep', suffix_filter='Robust-0-'),
                                                    [HOUR % ('0', '_dewarped')]),
        'controller._find_transient_images, 10 min': (lambda r: CT._find_transient_images(d(r), 'I', '10min'),
                                                      [f'{SB}-I-Taper-597s-Robust-0-{t}-image_dewarped.fits'
                                                       for t in ('20250110_073742', '20250110_074738')]),
        'science_agg._find_subband_image': (lambda r: SA._find_subband_image(d(r), 'I', 'deep', 'Taper', 'Robust-0.75-'),
                                            [HOUR % ('0.75', '_dewarped')]),
        'pipeline_utils.find_deep_image': (one(lambda r: PU.find_deep_image(r, 73)), [HOUR % ('0', '.pbcorr')]),
    }


def _phase3_finders(monkeypatch, root):
    from exopipe.phase3 import tenmin_frames as TF
    from exopipe.phase3.followup import resolve as RS
    from exopipe.phase3.lib.masters import coadd as CO, constituents as CS
    sci = lambda r: r                                                   # noqa: E731
    monkeypatch.setattr(RS.C, 'PHASE2_ARCHIVE', os.path.join(root, 'phase2')); monkeypatch.setattr(RS.C, 'PHASE2_FAST', os.path.join(root, 'none'))
    monkeypatch.setattr(RS.fits, 'getheader', lambda p, **k: {'DATE-OBS': '2025-01-10T08:02:34'})
    one = lambda f: lambda r: [p for p in [f(r)] if p]                  # noqa: E731
    tmin = [f'{SB}-I-Taper-597s-Robust-0-{t}-image_dewarped.fits' for t in ('20250110_073742', '20250110_074738')]
    return {
        'resolve.phase2_image': (one(lambda r: RS.phase2_image('07h', '2025-01-10', SB, 'I', 'deep')), [HOUR % ('0', '.pbcorr_dewarped')]),
        'resolve.phase2_subband_image': (one(lambda r: RS.phase2_subband_image('07h', '2025-01-10', SB, 'I', 'deep')),
                                         [HOUR % ('0.75', '_dewarped')]),
        'resolve.phase2_10min_images': (lambda r: [p for p, _h in RS.phase2_10min_images('07h', '2025-01-10', SB, 'I')], tmin),
        'coadd.find_10min_images': (lambda r: [p for p, _i in CO.find_10min_images(sci(r), '73', 'I')], tmin),
        'tenmin_frames._p2_10min_files': (lambda r: [p for _t, p, _h in TF._p2_10min_files(r, SB, 'I')], tmin),
        'constituents.pbcorr_only': (lambda r: CS.pbcorr_only(sci(r), SB, 'Taper_R0'),
                                     [HOUR % ('0', '.pbcorr'), HOUR % ('0', '.pbcorr_dewarped')]),
    }


def _both(find, want, full, without):
    assert _names(find(full)) == sorted(want)
    assert _names(find(without)) == []                                  # no tapered image: none, not another kind


OTHERS = tuple(k for k in KINDS if k != 'Taper')


def test_phase1_transient_finder(tmp_path):
    full, without = _night(tmp_path / 'a', KINDS, 'phase1'), _night(tmp_path / 'b', OTHERS, 'phase1')
    f, g = _process_subband_finder(full), _process_subband_finder(without)
    for pol, cat, suffix, want in (('I', 'deep', 'Robust-0-', [f'{SB}-I-Deep-Taper-Robust-0-image-{T}_dewarped.fits']),
                                   ('V', 'deep', None, [f'{SB}-V-Taper-Deep-image-{T}_dewarped.fits']),
                                   ('I', '10min', None, [f'{SB}-I-Taper-10min-{t}-image_dewarped.fits' for t in ('20250110_073742', '20250110_074738')])):
        assert _names(f(pol, cat, suffix)[0]) == sorted(want) and g(pol, cat, suffix) == ([], 'none')


@pytest.mark.parametrize('dewarped', [True, False])
def test_phase1_transient_finder_in_the_work_folder(tmp_path, dewarped):
    """The second search (a prior run's dewarped images in the work folder) and the third (the images as made)."""
    end, kind = ('_dewarped.fits', 'dewarped') if dewarped else ('.fits', 'raw')
    for sub, kinds in (('a', KINDS), ('b', OTHERS)):
        root = _night(tmp_path / sub, kinds, 'phase1')
        if not dewarped:
            for p in glob.glob(f'{root}/{SB}/*/*/*_dewarped.fits'):
                os.remove(p)
        f = _process_subband_finder(root, science=str(tmp_path / 'empty'))
        for pol, cat, suffix, want in (('I', 'deep', 'Robust-0.75-', [f'{SB}-I-Deep-Taper-Robust-0.75-image-{T}']), ('V', 'deep', None, [f'{SB}-V-Taper-Deep-image-{T}']),
                                       ('V', '10min', None, [f'{SB}-V-Taper-10min-{t}-image' for t in ('20250110_073742', '20250110_074738')])):
            got, how = f(pol, cat, suffix)
            assert (_names(got), how) == (([w + end for w in want], kind) if sub == 'a' else ([], 'none'))


def test_phase1_stacks(tmp_path, monkeypatch):
    got, noise = _phase1_stacks(_night(tmp_path / 'a', KINDS, 'phase1'), monkeypatch)
    assert noise == [f'{SB}-V-Taper-Deep-image-{T}_dewarped.fits']
    for b in ('Red', 'Green', 'Blue'):
        for k in ('Taper', 'NoTaper'):
            for r in ('0', '0.75'):
                assert got[f'Wideband_{b}_I_deep_{k}_Robust-{r}.fits'] == [f'{SB}-I-Deep-{k}-Robust-{r}-image-{T}_dewarped.fits']
        assert got[f'Wideband_{b}_V_deep_Taper_Robust-0.fits'] == [f'{SB}-V-Taper-Deep-image-{T}_dewarped.fits']
    others = _night(tmp_path / 'b', ('NoTaper', 'Taper2', 'Diffuse'), 'phase1')
    assert _phase1_stacks(others, monkeypatch) == ({}, [])              # no tapered V image: no weight, nothing stacked
    _touch(f'{others}/{SB}/V/deep', [f'{SB}-V-Taper-Deep-image-{T}_dewarped.fits'])
    assert {p.split('_', 2)[2] for p in _phase1_stacks(others, monkeypatch)[0]} == {'I_deep_NoTaper_Robust-0.fits', 'I_deep_NoTaper_Robust-0.75.fits',
                                                                                    'V_deep_Taper_Robust-0.fits'}


@pytest.mark.parametrize('name', list(_phase2_finders()))
def test_phase2_finder(tmp_path, name):
    _both(*_phase2_finders()[name], _night(tmp_path / 'a', KINDS, 'phase2'), _night(tmp_path / 'b', OTHERS, 'phase2'))


def test_phase2_deep_image_falls_back_to_the_tapered_raw_image(tmp_path):
    """pipeline_utils.find_deep_image: beam-corrected images of other kinds alone do not stop the search for the tapered raw one."""
    from exopipe.phase2 import pipeline_utils as PU
    d = _touch(tmp_path / SB / 'I/deep', [f'{SB}-I-{k}-3581s-Robust-0-{T}-image{e}.fits' for k in OTHERS for e in ('', '.pbcorr')])
    assert PU.find_deep_image(str(tmp_path), 73) is None
    _touch(d, [HOUR % ('0', '')])
    assert os.path.basename(PU.find_deep_image(str(tmp_path), 73)) == HOUR % ('0', '')


def test_phase2_matching_i(tmp_path):
    """controller._find_matching_i asks for the time BEFORE the taper token, an order no archived name has (there it finds nothing,
    before this change and after it); given such names it takes the tapered one."""
    from exopipe.phase2 import phase2_controller as CT
    t = '20250110_073742'
    d = _touch(tmp_path / 'a', [f'{SB}-I-{t}-{k}-image{e}.fits' for k in KINDS for e in ('', '_dewarped')])
    e = _touch(tmp_path / 'b', [f'{SB}-I-{t}-{k}-image_dewarped.fits' for k in OTHERS])
    v = f'{SB}-V-Taper-597s-Robust-0-{t}-image_dewarped.fits'
    assert _names([CT._find_matching_i(v, d, SB, '10min')]) == [f'{SB}-I-{t}-Taper-image_dewarped.fits']
    assert CT._find_matching_i(v, e, SB, '10min') is None


@pytest.mark.parametrize('name', ['resolve.phase2_image', 'resolve.phase2_subband_image', 'resolve.phase2_10min_images', 'coadd.find_10min_images',
                                  'tenmin_frames._p2_10min_files', 'constituents.pbcorr_only'])
def test_phase3_finder(tmp_path, monkeypatch, name):
    a, b = tmp_path / 'a', tmp_path / 'b'; nights = {}
    for root, kinds in ((a, KINDS), (b, OTHERS)):
        nights[root] = _night(root / 'phase2/07h/2025-01-10/Science_20260527_001300', kinds, 'phase2')
    find, want = _phase3_finders(monkeypatch, str(a))[name]
    assert _names(find(nights[a])) == sorted(want)
    find, _ = _phase3_finders(monkeypatch, str(b))[name]
    got = _names(find(nights[b]))
    if name == 'resolve.phase2_subband_image':                          # documented: another image only when the survey's is absent
        assert got and taper_kind(got[0]) != 'Taper'
    else:
        assert got == []


def test_the_masters_time_block_comes_from_the_tapered_image(tmp_path, monkeypatch):
    """coadd._phase2_time_source takes the longest of the night's images: here the other kinds are the longer ones."""
    from exopipe.phase3.lib.masters import coadd as CO
    real = glob.glob
    monkeypatch.setattr(CO, 'glob', types.SimpleNamespace(glob=lambda p, **k: real(p.replace('/lustre/pipeline/exopipe', str(tmp_path)), **k)))
    monkeypatch.setattr(CO.fits, 'getheader', lambda p, **k: {'DURATION': 3581. if taper_kind(p) == 'Taper' else 4000.})
    f = tmp_path / 'phase2/07h/2025-01-10/Science_20260527_001300'
    for scope, name in (('Red', 'Red_I_deep_%s_Robust-0.75_dewarped_20250110_LST07h.fits'), (SB, f'{SB}-I-%s-3581s-Robust-0.75-{T}-image_dewarped.fits')):
        d = _touch(f / scope / 'I/deep', [name % k for k in OTHERS])
        assert CO._phase2_time_source('07h', '2025-01-10', 'Red') is None                     # the second pattern looks in every scope
        _touch(d, [name % 'Taper'])
        assert os.path.basename(CO._phase2_time_source('07h', '2025-01-10', scope)) == name % 'Taper'
        os.remove(os.path.join(d, name % 'Taper'))


def test_flux_check_takes_the_tapered_image(tmp_path, monkeypatch, capsys):
    """photometry/flux_check_cutout.run_flux_check, its three name patterns in turn; the measurement itself is not run."""
    from exopipe.phase3.lib.photometry import flux_check_cutout as FX
    seen = set()
    monkeypatch.setattr(FX, 'CASA_TASKS_AVAILABLE', True)
    monkeypatch.setattr(FX, 'process_cutout', lambda img, *a: seen.add(os.path.basename(img)))
    for sub, kinds in (('a', KINDS), ('b', OTHERS)):
        root = _night(tmp_path / sub, kinds, 'phase2')
        for end in ('.pbcorr_dewarped', '.pbcorr', ''):
            seen.clear()
            FX.run_flux_check(root)
            assert seen == ({HOUR % ('0.75', end)} if sub == 'a' else set()), end
            for p in glob.glob(f'{root}/{SB}/I/deep/*image{end}.fits'):                       # then the next pattern
                os.remove(p)
        FX.run_flux_check(root, exclude_subbands=(SB,))


@pytest.mark.parametrize('order', [False, True])
def test_wideband_solar_system_prefers_the_tapered_image(tmp_path, monkeypatch, order):
    """photometry/solar_system_cutout.process_wideband_solar_system, whatever the order of the folder; the measurement is not run."""
    from exopipe.phase3.lib.photometry import solar_system_cutout as SS
    seen, real = [], glob.glob

    def stop(p, *a, **k):
        seen.append(os.path.basename(p))
        raise OSError('the image is not read in this test')
    monkeypatch.setattr(SS, 'robust_measure_flux', lambda *a, **k: None)
    monkeypatch.setattr(SS, 'SOLAR_SYSTEM_BODIES', ['moon'])
    monkeypatch.setattr(SS, 'glob', types.SimpleNamespace(glob=lambda p, **k: sorted(real(p, **k), reverse=order)))
    monkeypatch.setattr(SS, 'fits', types.SimpleNamespace(open=stop))
    _touch(tmp_path / 'Wideband', [f'Red_{s}_deep_{k}_Robust-0.fits' for s, ks in (('I', KINDS), ('V', ('Taper',))) for k in ks])
    SS.process_wideband_solar_system(str(tmp_path))
    assert seen == ['Red_I_deep_Taper_Robust-0.fits']


def test_the_beam_gate_reads_the_tapered_image(tmp_path):
    """search/wideband_admission.survey_image: the dewarped tapered image first, then the tapered one as made, and none when the night
    has only other kinds (until 2026-12-27 a subband's untapered image, which sorts first, was read)."""
    from exopipe.phase3.lib.search import wideband_admission as W
    red = lambda k, e: f'Red_I_deep_{k}_Robust-0.75{e}_20250110_LST07h.fits'                                                # noqa: E731
    f = tmp_path / '07h/2025-01-10/Science_20260527_001300'
    for scope, names, raw in ((SB, lambda k, e: f'{SB}-I-{k}-3581s-Robust-0.75-{T}-image{e}.fits', ('', '.pbcorr')), ('Red', red, ('',))):
        d = _touch(f / scope / 'I/deep', [names(k, e) for k in OTHERS for e in ('', '_dewarped', '.pbcorr_dewarped')])
        assert W.survey_image(tmp_path, '07h', '2025-01-10', scope) is None
        _touch(d, [names('Taper', e) for e in raw])
        assert os.path.basename(W.survey_image(tmp_path, '07h', '2025-01-10', scope)) == names('Taper', '')
        _touch(d, [names('Taper', '_dewarped'), names('Taper', '.pbcorr_dewarped')])
        assert os.path.basename(W.survey_image(tmp_path, '07h', '2025-01-10', scope)) == names('Taper', '_dewarped')
    src = {n: open(os.path.join(REPO, 'exopipe/phase3/lib/search', n + '.py'), encoding='utf-8').read() for n in ('deep_search', 'wideband_admission')}
    assert src['deep_search'].count('_WBA.survey_image(_p2, lst, _kd(d), scope)') == 1 and "_irob_f" not in src['deep_search']
    assert src['wideband_admission'].count('survey_image(phase2_root, lst, date, member)') == 1                     # one finder, both places


def test_the_10_minute_frames_fall_back_to_the_tapered_raw_image(tmp_path, monkeypatch):
    from exopipe.phase3 import tenmin_frames as TF
    monkeypatch.setattr(TF.fits, 'getheader', lambda p, **k: {'DATE-OBS': '2025-01-10T08:02:34'})
    d = _touch(tmp_path / SB / 'I/10min', [f'{SB}-I-{k}-597s-Robust-0-20250110_073742-image.fits' for k in OTHERS])
    assert TF._p2_10min_files(str(tmp_path), SB, 'I') == []
    _touch(d, [f'{SB}-I-Taper-597s-Robust-0-20250110_073742-image.fits'])
    assert [os.path.basename(p) for _t, p, _h in TF._p2_10min_files(str(tmp_path), SB, 'I')] == [f'{SB}-I-Taper-597s-Robust-0-20250110_073742-image.fits']


def test_a_stack_key_names_its_kind():
    from exopipe.phase3.lib.masters.coadd import classify_variant
    keys = [classify_variant(f'{SB}-I-{k}-3581s-Robust-0.75-{T}-image_dewarped.fits', 'I', 'deep', True) for k in KINDS]
    assert len(set(keys)) == len(KINDS) and all(f'_{k}_' in key for k, key in zip(KINDS, keys))


# ---- 3. the checks for the pinned finders ------------------------------------------------------------------------------
@pytest.mark.parametrize('name', [f'{SB}-I-Deep-Taper2-Robust-0.75-image-{T}.fits', f'{SB}-I-Deep-Diffuse-Robust-0-image-{T}.fits',
                                  f'{SB}-I-Deep-Robust-0.75-image-{T}.fits', f'{SB}-I-Taper-NoTaper-image-{T}.fits'])
@pytest.mark.parametrize('folder', ['I/deep', 'V/deep', 'I/10min', 'V/10min'])
def test_phase2_refuses_another_kind(tmp_path, name, folder):
    root = _night(tmp_path, ('Taper', 'NoTaper'), 'phase2')
    _touch(f'{root}/{SB}/I/diffuse', [f'{SB}-I-Deep-Diffuse-Robust-0-image-{T}.fits'])        # their own folder: allowed
    _touch(f'{root}/{SB}/I/deep', ['x.fits.pybdsf.log'])
    n = refuse_other_kinds_in(root, [SB, '13MHz'])                                             # a subband without a folder: nothing
    assert n == len(glob.glob(f'{root}/{SB}/[IV]/deep/*.fits') + glob.glob(f'{root}/{SB}/[IV]/10min/*.fits'))
    _touch(f'{root}/{SB}/{folder}', [name])
    with pytest.raises(OtherImageKind, match='neither Taper nor NoTaper') as e:
        refuse_other_kinds_in(root, ['13MHz', SB])
    assert name in str(e.value) and f'{SB}/{folder}' in str(e.value)


def test_phase2_checks_before_it_looks_for_an_image():
    """main(): the check follows the copy-in and stands before the header step, the beam and the cascade, outside any 'if' or 'try'."""
    from exopipe.phase2 import phase2_controller as CT
    main = [n for n in ast.parse(open(CT.__file__, encoding='utf-8').read()).body if isinstance(n, ast.FunctionDef) and n.name == 'main'][0]
    line = lambda name: min(n.lineno for n in ast.walk(main) if isinstance(n, ast.Call)                                     # noqa: E731
                            and name in (getattr(n.func, 'id', ''), getattr(n.func, 'attr', '')))
    at = line('refuse_other_kinds_in')
    assert any(s.lineno == at for s in main.body)
    assert line('copy_to_nvme') < at < min(line(f) for f in ('correct_interval_headers', 'check_beam_times', 'correct_hour_at_middle',
                                                              'run_cascade_dewarping', 'run_wideband_formation', 'run_all_photometry'))


def test_phase3_resolver_refuses_another_kind(tmp_path):
    from exopipe.phase3.core.record import Refusal
    from exopipe.phase3.lib.masters import input_resolver as R
    sci = _night(tmp_path / '07h/2025-01-10/Science_20260527_001300', ('Taper', 'NoTaper'), 'phase2')
    for s in 'IV':
        _touch(f'{sci}/Red/{s}/deep', [f'Red_{s}_deep_{k}_Robust-{r}_dewarped_20250110_LST07h.fits' for k in ('Taper', 'NoTaper') for r in ('0', '0.75')])
    calls = {'I': [lambda: R.find_subband_alignment_image(sci, 73), lambda: R.find_subband_variant_image(sci, 73, 'NoTaper_R0')],
             'V': [lambda: R.find_stokes_v_deep_image(sci, '73')]}
    bands = {'I': [lambda: R.find_wideband_alignment_image(sci, 'Red', '07h', '2025-01-10'),
                   lambda: R.find_wideband_deep_images(sci, 'Red', 'I', 'Taper_R0')], 'V': [lambda: R.find_stokes_v_deep_image(sci, 'Red'),
                                                                                 lambda: R.find_wideband_deep_images(sci, 'Red', 'V', 'Taper_R0')]}
    for scope, group in ((SB, calls), ('Red', bands)):
        for s, fs in group.items():
            assert all(taper_kind(f()) in ('Taper', 'NoTaper') and f'/{s}/deep/' in f() for f in fs)
            bad = os.path.join(_touch(f'{sci}/{scope}/{s}/deep', ['a-Taper2-Robust-0.75-image_dewarped.fits']), 'a-Taper2-Robust-0.75-image_dewarped.fits')
            for f in fs:
                with pytest.raises(Refusal, match='a-Taper2-Robust-0.75'):
                    f()
            os.remove(bad)


def test_a_missing_folder_is_no_refusal(tmp_path):
    from exopipe.phase3.lib.masters import input_resolver as R
    assert R.find_subband_alignment_image(str(tmp_path), 73) is None and refuse_other_kinds(_touch(tmp_path / 'e', [])) == []


def test_the_coadd_finders_and_their_copies_choose_by_kind(tmp_path):
    """The five finders of the co-add and core.inputs' copy of them, in folders where images of the other kinds sort first and are
    the only dewarped ones."""
    from exopipe.phase3.core import inputs as IN
    from exopipe.phase3.lib.masters import coadd as CO
    sci = str(tmp_path / 'Science_20260527_001300')
    for scope in ('73MHz', 'Red'):
        for s in 'IV':
            _touch(f'{sci}/{scope}/{s}/deep',
                   [f'{scope}-{s}-Deep-{k}-Robust-{r}-image-20250110_1.fits'.replace('-image-20250110_1.fits', e)
                    for k in ('Diffuse', 'Taper2') for r in ('0', '0.75') for e in ('-image_dewarped.fits', '-20250110-image.fits')]
                   + [f'{scope}-{s}-Deep-{k}-Robust-{r}-20250110-image.fits' for k in ('Taper', 'NoTaper') for r in ('0', '0.75')])
    got = {'I survey, subband': (CO.find_subband_alignment_image(sci, 73), IN.survey_subband(sci, 73)[0], '-I-Deep-Taper-Robust-0.75-'),
           'I survey, band': (CO.find_wideband_alignment_image(sci, 'Red', '07h', '2025-01-10'), IN.survey_wideband(sci, 'Red')[0], '-I-Deep-Taper-Robust-0.75-'),
           'V, subband': (CO.find_stokes_v_deep_image(sci, '73'), IN.stokes_v_image(sci, '73'), '-V-Deep-Taper-Robust-0-'),
           'V, band': (CO.find_stokes_v_deep_image(sci, 'Red'), IN.stokes_v_image(sci, 'Red'), '-V-Deep-Taper-Robust-0-')}
    for v in ('Taper_R0', 'NoTaper_R0', 'NoTaper_R075', 'Taper_R075'):
        want = f'-I-Deep-{v.split("_")[0]}-Robust-{"0.75" if v.endswith("075") else "0"}-'
        got[f'{v}, subband'] = (CO.find_subband_variant_image(sci, 73, v), IN.variant_subband(sci, 73, v), want)
        got[f'{v}, band'] = (CO.find_wideband_deep_images(sci, 'Red', 'I', v), IN.variant_wideband(sci, 'Red', 'I', v), want)
    bad = {k: (a, b) for k, (a, b, want) in got.items() if a != b or a is None or want not in os.path.basename(a)}
    assert not bad, bad


# ---- 4. the pinned text ------------------------------------------------------------------------------------------------
def test_the_pinned_finders_are_unchanged():
    from exopipe.phase3.core import inputs as IN
    from exopipe.phase3.lib.masters import coadd as CO
    assert IN.pin_mismatches(open(CO.__file__, encoding='utf-8').read()) == []


if __name__ == '__main__':
    sys.exit(pytest.main([os.path.abspath(__file__), '-q']))
