"""A Stokes V co-add takes nights of one X-Y calibration and is subtracted from nights of that calibration only (common/xy_curve.py; Gregg
2026-12-28: the existing co-adds are not remade, new Stokes V co-adds come from new nights, 10 at least). A night of before the new
calibration has no card. Each test fails if a night of the other calibration entered a Stokes V co-add, was subtracted from one or was
searched with it, if Stokes I lost a night, or if a night without the card were treated in another way than before.
Data-free. Run: python -m pytest tests/test_xy_curve.py
"""
import os
import sys

import numpy as np
import pytest
from astropy.io import fits

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, 'tests')]
os.environ.setdefault('EXOPIPE3_SITE', '/lustre/gh/main/exopipe_ops/exopipe3_site.py')

import test_sublst_nonmember as NMT                                              # noqa: E402
from exopipe.common import xy_curve as XY                                        # noqa: E402
from exopipe.phase3.config import CFG                                            # noqa: E402
from exopipe.phase3.core import inputs as I, validate                            # noqa: E402
from exopipe.phase3.core.record import Refusal                                   # noqa: E402
from exopipe.phase3.lib.flow import sublst_nonmember_refine as NR, tests as FT   # noqa: E402
from exopipe.phase3.lib.masters import admit_stages as AS, coadd as co, input_resolver as IR   # noqa: E402
from exopipe.phase3.lib.masters import sublst_nonmember as NM, tier_sublst as TS  # noqa: E402

NEW = 'array-frame-2'
OLD_NIGHT, NEW_NIGHT = '2025-01-01', '2026-12-29'
SURVEY = '23MHz/I/deep/23MHz-I-Taper-3600s-Robust-0.75-image_dewarped.fits'
V = '23MHz/V/deep/23MHz-V-Taper-3600s-Robust-0-image_dewarped.fits'
R0 = '23MHz/I/deep/23MHz-I-Taper-3600s-Robust-0-image_dewarped.fits'
BAND = [p.replace('23MHz', 'Blue') for p in (SURVEY, V)]


def image(path, curve=None, value=1.0, **cards):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h = fits.Header(cards)
    if curve:
        h[XY.CARD] = curve
    fits.writeto(path, np.full((4, 4), value, np.float32), h, overwrite=True)
    return path


@pytest.fixture
def cfg(tmp_path):
    CFG.authorize([], out=str(tmp_path))
    CFG.set('masters_build.V_XY_CURVE', 'fixed')          # whatever v2 runs with
    yield CFG
    CFG.reset()


@pytest.fixture
def cell(cfg, tmp_path):
    """({night: its Phase 2 folder}, the cell's folder): one night of before, one of the new calibration; the co-add's finders installed"""
    root, out = tmp_path / 'phase2', tmp_path / 'out'
    cfg.set('paths.PHASE2_ROOT', str(root))
    sd = {}
    for d, curve in ((OLD_NIGHT, None), (NEW_NIGHT, NEW)):
        sd[d] = str(root / '05h' / d / 'Science_1')
        for rel in [SURVEY, V, R0] + BAND:
            image(os.path.join(sd[d], rel), curve)
    (out / '05h_23MHz' / 'coadd_final').mkdir(parents=True)
    co._update_workdir(str(out))
    for s in (IR._WRITTEN, IR._LOADED, IR._PRINTED):
        s.clear()
    IR.install(co, 'core.inputs', 'same-state')
    yield sd, str(out / '05h_23MHz')
    cfg.set('masters_build.V_XY_CURVE', 'fixed')
    IR.install(co, 'coadd-finders', 'survey-image-flow')
    co._update_workdir(os.environ.get('P3_COADD_ROOT') or str(tmp_path))


def takes(sd):
    return [d for d in sorted(sd) if co.find_stokes_v_deep_image(sd[d], '23')]


def test_an_image_without_the_card_is_of_before():
    assert XY.of({}) == XY.of({XY.CARD: 'fixed '}) == 'fixed' and XY.of({XY.CARD: NEW}) == NEW


@pytest.mark.parametrize('curve, night, need', [('fixed', OLD_NIGHT, 3), (NEW, NEW_NIGHT, 10)])
def test_a_build_takes_the_nights_of_its_calibration_and_every_stokes_i_image(cfg, cell, curve, night, need):
    sd, cd = cell
    cfg.set('masters_build.V_XY_CURVE', curve)
    IR.install(co, 'core.inputs', 'same-state')
    other = ({OLD_NIGHT, NEW_NIGHT} - {night}).pop()
    assert takes(sd) == [night] and (co.MIN_DATES_FOR_V, co.V_XY_CURVE) == (need, curve)
    for d in sd:
        assert co.find_subband_variant_image(sd[d], '23', 'Taper_R0') and co.find_subband_alignment_image(sd[d], 23)
        assert bool(co.find_wideband_deep_images(sd[d], 'Blue', 'V', 'Taper_R0')) is (d == night)
    row, = IR.read_refusals(cd)
    assert (row['date'], row['product']) == (other, 'V') and 'X-Y calibration' in row['reason']
    dates = [(d, sd[d], None) for d in sorted(sd)]
    assert IR.preview('05h', '23MHz', dates) == {'V': [other]} and IR.nights_left('05h', '23MHz', dates)['V'] == 1


def test_the_record_of_a_build_holds_after_the_setting_changed(cfg, cell):
    sd, cd = cell
    takes(sd)                                                                 # refuses the new night
    image(os.path.join(cd, 'coadd_final', 'V_deep_Taper_R0_23MHz.fits'))      # the co-add of this build
    cfg.set('masters_build.V_XY_CURVE', NEW)
    assert all(t['passed'] for t in validate.run('input_refusals', IR.refusals_path(cd)))
    image(os.path.join(sd[NEW_NIGHT], V))                                     # the night made again with the table of before
    assert 'X-Y calibration' in validate.run('input_refusals', IR.refusals_path(cd))[0]['detail']


def test_the_setting_needs_the_test_that_applies_it(cfg, cell):
    cfg.set('masters_build.V_XY_CURVE', NEW)
    with pytest.raises(Refusal, match='V_XY_CURVE'):
        IR.install(co, 'core.inputs', 'survey-image-flow')


def test_an_unreadable_image_is_refused(cell):
    sd, _ = cell
    open(os.path.join(sd[OLD_NIGHT], V), 'w').close()
    assert takes(sd) == []


@pytest.mark.parametrize('master, admitted', [(None, OLD_NIGHT), (NEW, NEW_NIGHT)])
def test_an_admitted_night_has_stokes_v_when_the_co_add_is_of_its_calibration(cell, master, admitted):
    sd, cd = cell
    image(os.path.join(cd, 'coadd_final', 'V_deep_Taper_R0_23MHz.fits'), master)
    with IR.read_only():
        got = {d: AS.v_status(co, sd[d], '23') for d in sd}
    other = ({OLD_NIGHT, NEW_NIGHT} - {admitted}).pop()
    assert got == {d: (os.path.join(sd[d], V), 'admitted') for d in sd}
    waits = {d: AS.v_wait(got[d][0], os.path.join(cd, 'coadd_final', 'V_deep_Taper_R0_23MHz.fits'), '05h_23MHz', d) for d in sd}
    assert waits[admitted] is None and waits[other].startswith('admitted, nothing subtracted (')     # core/v_state.py
    assert I.v_master_curve(cd, 'Blue') is None and not IR.read_refusals(cd)
    assert takes(sd) == [OLD_NIGHT]                                            # afterwards a build's own rule holds again


@pytest.mark.parametrize('curve, card', [(None, None), ('fixed', None), (NEW, NEW)])
def test_the_co_add_names_the_calibration_and_not_its_template_night(tmp_path, curve, card):
    ims = [image(str(tmp_path / f'{k}.fits'), value=k, BMAJ=0.2, BMIN=0.2, BPA=0.0) for k in (1, 2, 3)]
    template = fits.Header({XY.CARD: 'of-the-template', 'LEAKCOR': True, 'VANTOUT': '1,22', 'BUNIT': 'Jy/beam',
                            'LEAKVER': 'night-v5', 'LEAKC': -0.004, 'LEAKCERR': 0.0002, 'LEAKN': 2000})
    out = str(tmp_path / 'master.fits')
    co.coadd_inverse_variance(ims, [1, 1, 1], out, template, **({} if curve is None else {'curve': curve}))
    h = fits.getheader(out)
    assert (h.get(XY.CARD), h.get('LEAKCOR'), h.get('VANTOUT'), h['BUNIT']) == (card, None, None, 'Jy/beam')
    assert not set(XY.LEAK_CARDS) & set(h) and h['LEAKVER'] == 'night-v5'
    assert template[XY.CARD] == 'of-the-template'


# The 10-minute images ------------------------------------------------------------------------------------------------------
def stamp(path, curve):
    with fits.open(path, mode='update', memmap=False) as h:
        h[0].header[XY.CARD] = curve


@pytest.mark.parametrize('rule', ['wait', 'none'])
@pytest.mark.parametrize('of_stack, of_master, left', [(NEW, None, True), (None, NEW, True), (NEW, NEW, False)])
def test_ten_minute_stokes_v_is_subtracted_within_one_calibration(of_stack, of_master, left, rule, monkeypatch):
    """left: Stokes V of another calibration than the co-add's: not made ('wait'), or made with nothing subtracted ('none')"""
    sb = '18MHz'
    monkeypatch.setattr(CFG.masters_admit, 'V_OTHER_STATE', rule)
    waits = left and rule == 'wait'
    with NMT.Tree(sbs=(sb,), windows=(0, 1)) as t:
        for k in t.windows:
            if of_stack:
                stamp(t.window(sb, 'V', k), of_stack)
            if of_master:
                t.write_master(sb, 'V', k, **{XY.CARD: of_master})
        run, _ = t.run()
        u = NMT.unit(run, sb)
        assert u.status == 'done', u.reason
        assert t.residuals() == sorted(t.resid(sb, S, k) for S in ('I' if waits else 'IV') for k in t.windows)
        assert not u.refused_items and [x.status for x in run.units if x.name == u.name + '_V'] == (['waiting'] if waits else [])
        assert waits or {fits.getheader(t.resid(sb, 'V', k)).get('VCOADD') for k in t.windows} == {'none' if left else None}
        assert {fits.getheader(t.resid(sb, 'I', k)).get('VCOADD') for k in t.windows} == {None}
        a = NM.assess(run, t.root, NMT.LST, NMT.CELL, sb, ('I', 'V'), NM.stack_evidence_kind(), NM._exclusion_gate(NMT.LST, sb, NMT.NEW)[0],
                      bare=left and not waits)
        assert set(NR.windows_to_align(a)[2].items()) == ({(('V', k), 'other-curve') for k in t.windows} if waits else set())


def test_a_stack_that_does_not_name_its_calibration_is_refused(monkeypatch, tmp_path):
    sb = '18MHz'
    p = image(str(tmp_path / 'v.fits'), NEW)
    monkeypatch.setattr(I, 'latest_science_dir', lambda lst, date: 'x')
    monkeypatch.setattr(I, 'stokes_v_image', lambda sci, scope: p if (sci, scope) == ('x', '18') else None)
    with NMT.Tree(sbs=(sb,), windows=(0, 1)) as t:
        run, _ = t.run()
        NMT.refused(run, sb, 'N-14', 'do not name the X-Y calibration')
        assert t.residuals() == []


def test_the_model_of_owed_residuals_leaves_the_same_windows_out(tmp_path):
    weights = {'2025-01-01': 1.0, '2025-01-02': 0.0, '2026-12-28': 1.0, NEW_NIGHT: 0.0}     # a night in the Master owes its residual always
    stacks = {(S, 0): {d: image(str(tmp_path / f'{S}_{d}.fits'), NEW if d > '2026' else None) for d in weights} for S in 'IV'}
    owed = {(S, 0, d) for S in 'IV' for d in weights}
    assert FT.other_curve(stacks, weights, owed) == {('V', 0, NEW_NIGHT)}
    assert FT.other_curve(stacks, weights, owed - {('V', 0, NEW_NIGHT)}) == set()


@pytest.mark.parametrize('curves, want', [([None] * 2, ('fixed', None)), ([NEW] * 10, (NEW, None)), ([NEW] * 9, (None, '9 nights')),
                                          ([NEW] * 10 + [None], (None, 'different X-Y calibrations'))])
def test_ten_minute_stokes_v_masters_need_ten_nights_of_one_calibration(monkeypatch, tmp_path, curves, want):
    nights = {f'2027-01-{k + 1:02d}': c for k, c in enumerate(curves)}
    stacks = [image(str(tmp_path / f'05h_{d}' / '23MHz' / 'V' / f'{k}.fits'), c) for d, c in nights.items() for k in (0, 1)]
    stacks.append(image(str(tmp_path / '05h_2027-02-01' / '23MHz' / 'V' / '0.fits'), 'of a night with weight 0'))
    monkeypatch.setattr(FT, '_weights', lambda lst, sb: (dict.fromkeys(nights, 1.0), 'weights.csv'))
    curve, why = TS.v_masters_curve('05h', '23MHz', stacks)
    assert curve == want[0] and (want[1] is None) == (why is None) and (why is None or want[1] in why), (curve, why)


# Phase 2 --------------------------------------------------------------------------------------------------------------------
def test_a_band_of_different_calibrations_is_not_formed(monkeypatch, tmp_path):
    import test_wideband_every_member as W
    run_dir = W._p2_run_dir(tmp_path)
    stacked, full, rows = W._p2_stack(monkeypatch, run_dir, curve=lambda p: NEW if '/41MHz/' in p else 'fixed')
    assert {n.split('_')[0] for n in stacked} == {'Red', 'Blue'} and full == []
    assert [(b, p) for b, p, _ in rows] == [('Green', 'every product'), ('Full', 'every product')] and NEW in rows[0][2], rows


@pytest.mark.parametrize('members, want', [((True, True, True), True), ((True, False, True), False), ((False, True, True), False),
                                           ((True, None, True), False), ((None, None, None), None)])
def test_a_band_has_the_leakage_corrected_when_every_member_has(tmp_path, members, want):
    """whichever member gives the header: LEAKCOR through the band stack and the Full image"""
    from exopipe.common import phase2_config
    from exopipe.phase2 import phase2_science_agg as SA
    sky, paths = {'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN', 'CTYPE3': 'FREQ', 'CRPIX1': 8., 'CRPIX2': 8., 'CDELT1': -.04, 'CDELT2': .04, 'CRVAL1': 10.,
                  'CRVAL2': 40., 'BMAJ': .1, 'BMIN': .1, 'BPA': 0., 'BUNIT': 'Jy/beam'}, []
    for mhz, v in zip((64, 69, 73), members):
        paths.append(str(tmp_path / f'{mhz}.fits'))
        fits.writeto(paths[-1], np.ones((16, 16), 'f4'), fits.Header({**sky, 'CRVAL3': phase2_config.SUBBAND_FREQ_HZ[f'{mhz}MHz']['center'],
                                                                     **({} if v is None else {'LEAKCOR': v})}))
    assert SA._stack_images(paths, [1.] * 3, str(tmp_path / 'band.fits'), 'test')
    bands = dict(zip(('Red', 'Green', 'Blue'), paths))
    assert SA._create_one_full_product(('V/deep/f.fits', bands, dict.fromkeys(bands, 1.), dict.fromkeys(bands, 5), 50e6, 18e6, 85e6, 15, str(tmp_path), ())) is not None
    for p in (tmp_path / 'band.fits', next((tmp_path / 'Full').rglob('*.fits'))):
        assert fits.getheader(str(p)).get('LEAKCOR') is want


def test_bands_of_different_calibrations_give_no_full(monkeypatch, tmp_path):
    import test_wideband_every_member as W
    blue = tuple(f'/{sb}/' for sb in W.BANDS['Blue'])
    stacked, full, rows = W._p2_stack(monkeypatch, W._p2_run_dir(tmp_path), curve=lambda p: NEW if any(b in p for b in blue) else 'fixed')
    assert {n.split('_')[0] for n in stacked} == {'Red', 'Green', 'Blue'} and full == []
    assert [(b, p) for b, p, _ in rows] == [('Full', 'every product')] and NEW in rows[0][2], rows
