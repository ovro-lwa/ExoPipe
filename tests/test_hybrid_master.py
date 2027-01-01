#!/usr/bin/env python3
"""The hybrid route, pull request PR-4 (plan/specs/hybrid.md section 4): the hybrid and full stages (lib/hybrid/master.py, the
content-test classes hybrid_master_product, hybrid_pbdiffuse and hybrid_record in lib/hybrid/tests.py, and
steps/hybrid.hybrid_master_unit).

Data-free (CI):
  1. the constants bound from the config equal production's (NL 62, 71, 944-949, 1109-1111, 1681; the tolerances of NL 1134,
     1220, 1247, 1259 and 1300);
  2. the record content tests: a record of the rule passes every test; each rule broken alone fails its own test (identity, NaN
     mask, large scales, small scales outside the caveat scopes, the verdict, compact sources with the 18 MHz tolerance, the
     beam-corrected identity, the CLEAN residual's read-back or recorded reason, a product changed after its record);
  3. stack_refused finds a refused Taper residual stack in the stack unit's v2 record;
  4. the unit: no reconstruction record = no input; a wideband member without a passed hybrid refuses; a refusal removes what
     the unit wrote; the CLEAN residual a refused Taper residual stack costs is a refused item (the unit done); the unit's
     inputs are the files the stage read, never its own outputs; its admitted nights are the hybrid's span.
Cluster parity (not here): 18h 46 MHz R075, 04h Blue R075 (striation-restored base) and 18h Full R0 against production's
products and records, run by hand on lwacalim07; the record tests over production's 912 hybrid records.
Run: python tests/test_hybrid_master.py   (or under pytest)
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
from astropy.io import fits

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.config import CFG  # noqa: E402
from exopipe.phase3.core import record, validate  # noqa: E402
from exopipe.phase3.lib.hybrid import master as M  # noqa: E402
from exopipe.phase3.lib.hybrid import pairs as PR, recon as REC  # noqa: E402
import exopipe.phase3.lib.hybrid.tests  # noqa: E402,F401
from exopipe.phase3.lib.hybrid.common import HOUR_GEN  # noqa: E402
from exopipe.phase3.lib.install.steps_common import md5  # noqa: E402
from exopipe.phase3.steps import hybrid as HS  # noqa: E402

TMP = os.path.join(os.environ.get('TMPDIR', tempfile.gettempdir()), 'test_hybrid_master')
RED = ('18MHz', '23MHz', '27MHz', '32MHz', '36MHz')
GREEN = ('41MHz', '46MHz', '50MHz', '55MHz', '59MHz')
BLUE = ('64MHz', '69MHz', '73MHz', '78MHz', '82MHz')
NAME = '46MHz_I_deep_Taper_Robust-0.75_shflux_mdewarp{pb}_dewarped_aligned_coadd_lsrecon_lsfill{cr}_LST18h_20250405-20251014_N015.fits'


def test_bind_equals_production():
    g = M.bind()
    want = dict(HYB_U_IN=30.0, HYB_U_OUT=60.0, OWN_BEAM_MAX=1e-4, IDENTITY=1e-5, LARGE_REL=1e-3, STRIATION_IDENTITY=1e-6,
                STRIATION_SELECTION='/lustre/pipeline/exopipe/phase3/mosaic/Run_FEATHER3_20241218-20251029/tables/selection_20261022.csv',
                STRIATION_RESTORED='/lustre/gh/main/phase3/lsrecon/striation_hour_numbers_20261229',
                STRIATION_SCOPES=('59MHz', '64MHz', '69MHz', '73MHz', '78MHz', '82MHz', 'Blue'),
                COADD_SB='/data07/gh/phase3/coadd_sb', HYB_SMALL_LIMIT=5e-3, RECON_GEN='lsrecon-v3-horizon-grad',
                PBDIFFUSE_WEIGHTING='R0')
    bad = {k: (g[k], v) for k, v in want.items() if g[k] != v}
    assert not bad, bad
    assert {k: tuple(v) for k, v in g['WIDEBANDS'].items()} == dict(Red=RED, Green=GREEN, Blue=BLUE, Full=RED + GREEN + BLUE)
    assert set(g['RAW_NIGHT_CAVEAT']) == {('13h', '64MHz')}      # the archived caveat; the ruled 11-19 cells by their stack records
    assert M.IDENTITY == 1e-5 and M.WIDEBANDS['Full'][-1] == '82MHz'           # bound as module globals for the ported functions


def _write(path, data, **cards):
    h = fits.Header({'CTYPE1': 'RA---SIN', 'CTYPE2': 'DEC--SIN', 'CRVAL1': 270.0, 'CRVAL2': 37.0, 'CRPIX1': 9.0, 'CRPIX2': 9.0,
                     'CDELT1': -0.5, 'CDELT2': 0.5})
    for k, v in cards.items():
        h[k] = v
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fits.writeto(path, np.asarray(data, np.float32), h, overwrite=True)
    return dict(path=path, prodname=cards.get('PRODNAME'), md5=md5(path))


def _good_record(scope='46MHz', root=None):
    root = root or os.path.join(TMP, 'rec')
    img = np.ones((16, 16))
    return dict(lst='18h', scope=scope, weighting='R075', span=dict(nights=[dict(date='2025-04-05'), dict(date='2025-10-14')]),
                test_hybrid=dict(max_rel_err=1e-8, nan_mask_ok=True, large_scale_rel=2e-4, small_scale_rel=1e-3, verdict='pass',
                                 small_scale_caveat=False, test_compact_sources=dict(n=200, median=0.99)),
                product=_write(os.path.join(root, 'h.fits'), img, PRODNAME=NAME.format(pb='', cr='')),
                product_pbcorr=dict(_write(os.path.join(root, 'p.fits'), img, PRODNAME=NAME.format(pb='_pbcorr', cr='')),
                                    test_hybrid_pbcorr=dict(verdict='pass', max_rel_err=1e-8, nan_masks_equal=True)),
                product_cleanres=dict(_write(os.path.join(root, 'c.fits'), img, PRODNAME=NAME.format(pb='', cr='_cleanres')),
                                      test_readback=dict(verdict='pass', max_rel_err=0.0)),
                test_strong_sources=dict(rows=[dict(of_limit=0.2)], limits=PR.flux_limits(), max_of_limit=PR.MAX_FLUX, verdict='pass', generation='hybrid-' + HOUR_GEN),
                cleanres_skipped=None)


def _tests(cls, rec, **ctx):
    os.makedirs(TMP, exist_ok=True)
    p = os.path.join(TMP, 'rec.json')
    with open(p, 'w') as f:
        json.dump(rec, f)
    return {r['name'].split('.', 1)[1]: r['passed'] for r in validate.run(cls, p, **ctx)}


def test_record_content_tests():
    got = _tests('hybrid_record', _good_record(), lst='18h', scope='46MHz', weighting='R075')
    assert set(got) == {'hybrid_record_unit', 'hybrid_test', 'hybrid_product_tests', 'hybrid_products', 'hybrid_strong_sources'} and all(got.values()), got

    def only(mutate, scope='46MHz'):
        r = _good_record(scope)
        r['scope'] = scope
        mutate(r)
        return [k for k, v in _tests('hybrid_record', r, lst='18h', scope=scope, weighting='R075').items() if not v]
    th = lambda **kw: (lambda r: r['test_hybrid'].update(**kw))
    assert only(th(max_rel_err=2e-5)) == ['hybrid_test']
    assert only(th(nan_mask_ok=False)) == ['hybrid_test']
    assert only(th(large_scale_rel=2e-3)) == ['hybrid_test']
    assert only(th(small_scale_rel=6e-3, verdict='caveat', small_scale_caveat=True)) == ['hybrid_test']      # not a caveat scope
    assert only(th(small_scale_rel=6e-3, verdict='caveat', small_scale_caveat=True), scope='82MHz') == []
    assert only(th(small_scale_rel=6e-3), scope='82MHz') == ['hybrid_test']                                # verdict must say caveat
    assert only(lambda r: r['test_hybrid']['test_compact_sources'].update(median=1.15)) == ['hybrid_test']
    assert only(lambda r: r['test_hybrid']['test_compact_sources'].update(median=1.15), scope='18MHz') == []  # 20% at 18 MHz
    assert only(lambda r: r['test_hybrid']['test_compact_sources'].update(n=49)) == ['hybrid_test']
    assert only(lambda r: r['product_pbcorr']['test_hybrid_pbcorr'].update(max_rel_err=2e-5)) == ['hybrid_product_tests']
    assert only(lambda r: r['product_cleanres']['test_readback'].update(verdict='FAILED')) == ['hybrid_product_tests']
    assert only(lambda r: r['product'].update(md5='0' * 32)) == ['hybrid_products']                        # changed after the record
    assert only(lambda r: r.update(product_cleanres=None, cleanres_skipped='T075 Taper residual stack refused: HG5')) == []
    assert only(lambda r: r.update(product_cleanres=None)) == ['hybrid_product_tests']                    # no reason recorded
    assert only(lambda r: r.update(weighting='R0')) == ['hybrid_record_unit']
    assert only(lambda r: r.pop('test_strong_sources')) == ['hybrid_strong_sources']                       # neither hybrid_unit nor hybrid_full may leave it out
    assert only(lambda r: r['test_strong_sources'].update(verdict='caveat')) == ['hybrid_strong_sources']  # not with hourly large scales
    assert only(lambda r: r['test_strong_sources'].update(verdict='caveat', generation='hybrid-lsrecon-v3-horizon-grad')) == []


def test_product_content_tests():
    d = os.path.join(TMP, 'prod')
    taper = _write(os.path.join(d, 'taper.fits'), np.ones((16, 16)))['path']
    ctx = dict(scope='46MHz', weighting='R075', taper=taper)
    for kind, pb, cr in (('hybrid', '', ''), ('pbcorr', '_pbcorr', ''), ('cleanres', '', '_cleanres')):
        p = _write(os.path.join(d, f'{kind}.fits'), np.ones((16, 16)), PRODNAME=NAME.format(pb=pb, cr=cr))['path']
        got = {r['name'].split('.', 1)[1]: r['passed'] for r in validate.run('hybrid_master_product', p, kind=kind, **ctx)}
        assert got == {'hybrid_name': True, 'hybrid_grid': True, 'hybrid_finite': True, 'hybrid_caveat_cards': True}, (kind, got)
        wrong = 'hybrid' if kind != 'hybrid' else 'pbcorr'                                            # the kind's token checked
        got = {r['name'].split('.', 1)[1]: r['passed'] for r in validate.run('hybrid_master_product', p, kind=wrong, **ctx)}
        assert [k for k, v in got.items() if not v] == ['hybrid_name'], (kind, got)
    p = _write(os.path.join(d, 'r0.fits'), np.ones((16, 16)), PRODNAME=NAME.format(pb='', cr=''))['path']
    got = {r['name'].split('.', 1)[1]: r['passed'] for r in validate.run('hybrid_master_product', p, kind='hybrid', **dict(ctx, weighting='R0'))}
    assert [k for k, v in got.items() if not v] == ['hybrid_name'], got                                   # robust from the weighting
    p = _write(os.path.join(d, 'shift.fits'), np.ones((16, 16)), PRODNAME=NAME.format(pb='', cr=''), CRVAL1=271.0)['path']
    got = {r['name'].split('.', 1)[1]: r['passed'] for r in validate.run('hybrid_master_product', p, kind='hybrid', **ctx)}
    assert [k for k, v in got.items() if not v] == ['hybrid_grid'], got
    blue = '82MHz_I_deep_Taper_Robust-0.75_shflux_mdewarp_dewarped_aligned_coadd_lsrecon_lsfill_LST18h_20250405-20251014_N015.fits'
    p = _write(os.path.join(d, 'b.fits'), np.ones((16, 16)), PRODNAME=blue)['path']
    got = {r['name'].split('.', 1)[1]: r['passed'] for r in validate.run('hybrid_master_product', p, kind='hybrid', **dict(ctx, scope='82MHz'))}
    assert [k for k, v in got.items() if not v] == ['hybrid_caveat_cards'], got                          # caveat scope: cards owed
    pbd = _write(os.path.join(d, 'PBdiffuse_deep_Full.fits'), np.full((16, 16), 0.5), LSDIAG='diffuse primary beam', BUNIT='')['path']
    got = {r['name'].split('.', 1)[1]: r['passed'] for r in validate.run('hybrid_pbdiffuse', pbd, taper=taper)}
    assert all(got.values()) and len(got) == 4, got
    pbd = _write(os.path.join(d, 'PBdiffuse_deep_Full.fits'), np.full((16, 16), 0.5), LSDIAG='diffuse primary beam', BUNIT='',
                 THERMNOI=1.0)['path']                                                       # a master card (Q3 ruling 2026-11-18)
    got = {r['name'].split('.', 1)[1]: r['passed'] for r in validate.run('hybrid_pbdiffuse', pbd, taper=taper)}
    assert [k for k, v in got.items() if not v] == ['pbdiffuse_header'], got


def test_stack_refused_from_v2_record():
    run_dir = os.path.join(TMP, 'sr')
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(os.path.join(run_dir, '18h_46MHz'))
    os.makedirs(os.path.join(run_dir, '_records', 'hybrid'))
    M.bind()
    assert M.stack_refused(run_dir, '18h', '46MHz', 'T075') is None                         # no record: not run
    item = dict(path=os.path.abspath(os.path.join(run_dir, '18h_46MHz', 'T075_residual_stack.fits')),
                reason='HG5: 18h 46MHz T075: test_stack_rebuild FAILED - REFUSING', gate='HG5')
    with open(os.path.join(run_dir, '_records', 'hybrid', 'stack.18h_46MHz_R075.json'), 'w') as f:
        json.dump(dict(status='done', refused_items=[item]), f)
    assert M.stack_refused(run_dir, '18h', '46MHz', 'T075') == item['reason']
    assert M.stack_refused(run_dir, '18h', '46MHz', 'T0') is None                           # the R0 unit has no record
    rp = os.path.join(run_dir, '_records', 'hybrid', 'stack.18h_46MHz_R075.json')
    for rec, want in ((dict(status='done', refused_items=[dict(item, gate='HG1')]), 'refused by HG1'),   # the hybrid's own base
                      (dict(status='error', reason='Traceback ...', refused_items=[]), 'its stack unit ended error')):
        with open(rp, 'w') as f:
            json.dump(rec, f)
        try:
            M.stack_refused(run_dir, '18h', '46MHz', 'T075')
            raise AssertionError(f'no refusal: {rec}')
        except REC.ReconRefusal as e:
            assert want in str(e), e
    open(os.path.join(run_dir, '18h_46MHz', 'T075_stack.json'), 'w').close()
    assert M.stack_refused(run_dir, '18h', '46MHz', 'T075') is None                         # a stack record: passed


def _unit(out, stage, scope, w, fn):
    run = record.Run('hybrid', ['test'], out, CFG)
    with run.unit(f'{stage}.18h_{scope}_{w}', stage=stage, lst='18h', scope=scope, weighting=w) as u:
        fn(u)
    return u


def test_hybrid_unit_outcomes():
    out = os.path.join(TMP, 'out')
    shutil.rmtree(out, ignore_errors=True)
    wd = os.path.join(out, '18h_46MHz')
    os.makedirs(wd)
    run = lambda: _unit(out, 'hybrid', '46MHz', 'R075', lambda u: HS.hybrid_master_unit(u, '18h', '46MHz', 'R075', out))
    u = run()
    assert u.status == 'no-input' and 'no reconstruction record' in u.reason, (u.status, u.reason)
    with open(os.path.join(wd, 'R075_lsrecon.json'), 'w') as f:
        json.dump(dict(prior=dict(sky_map='mmode'), pairs=[], test_absent_peaks=dict(limits=PR.peak_limits(), max_of_limit=PR.MAX_EXCESS, verdict='pass'),
                       test_source_flux=dict(limits=PR.flux_limits(), max_of_limit=PR.MAX_FLUX, verdict='pass')), f)
    plan = HS.hybrid_plan(out, '18h', '46MHz', 'R075')
    assert [os.path.basename(p) for p, _c in plan] == [
        'I_deep_Taper_R075_lsrecon_lsfill_46MHz.fits', 'I_deep_Taper_R075_lsrecon_lsfill_pbcorr_46MHz.fits',
        'I_deep_Taper_R075_lsrecon_lsfill_cleanres_46MHz.fits', 'R075_hybrid.json']
    taper = _write(os.path.join(TMP, 'archive', 'taper.fits'), np.ones((16, 16)))['path']
    an_input = os.path.join(wd, 'R075_lsrecon_model.fits')
    open(an_input, 'w').close()
    real = M.hybrid_unit
    from exopipe.phase3.lib.hybrid.stack import StackRefusal

    def stack_refusing(lst, scope, v, run_dir):
        open(plan[1][0], 'w').close()
        raise StackRefusal('18h 46MHz T075: the installed master holds nights excluded in data_decisions.csv - REFUSING', 'HG1')

    def refusing(lst, scope, v, run_dir):
        open(plan[0][0], 'w').close()                                   # a partial write the refusal must remove
        raise REC.ReconRefusal(f'{lst} {scope} {v}: test_hybrid FAILED: {{...}} - REFUSING')

    def passing(lst, scope, v, run_dir):
        M.READS.update((an_input, plan[0][0]))                          # an input, and an output read back
        rec = _good_record(root=wd)
        for k, (p, _c) in zip(('product', 'product_pbcorr'), plan[:2]):
            os.replace(rec[k]['path'], p)
            rec[k]['path'] = p
        os.remove(rec['product_cleanres']['path'])
        rec.update(taper_master=taper, product_cleanres=None, cleanres_skipped='T075 Taper residual stack refused: HG5 ...')
        with open(plan[3][0], 'w') as f:
            json.dump(rec, f)
        return rec
    try:
        M.hybrid_unit = refusing
        u = run()
        assert u.status == 'refused' and 'test_hybrid FAILED' in u.reason, (u.status, u.reason)
        assert not any(os.path.exists(p) for p, _c in plan)
        M.hybrid_unit = stack_refusing                  # a refusal of the stack library inside the span: refused, not an error
        u = run()
        assert u.status == 'refused' and 'excluded in data_decisions.csv' in u.reason, (u.status, u.reason)
        assert not any(os.path.exists(p) for p, _c in plan)
        os.makedirs(os.path.join(out, '_records', 'hybrid'), exist_ok=True)       # a stack unit that did not end done
        sr = os.path.join(out, '_records', 'hybrid', 'stack.18h_46MHz_R075.json')
        with open(sr, 'w') as f:
            json.dump(dict(status='error', reason='Traceback ...'), f)
        M.hybrid_unit = passing
        u = run()
        assert u.status == 'refused' and 'the stacks of 46MHz may not be used' in u.reason, (u.status, u.reason)
        os.remove(sr)
        M.hybrid_unit = passing
        u = run()
        assert u.status == 'done', (u.status, u.reason, [t for t in u.tests if not t['passed']])
        assert [(os.path.basename(r['path']), r['gate']) for r in u.refused_items] == [
            ('I_deep_Taper_R075_lsrecon_lsfill_cleanres_46MHz.fits', 'taper-residual-stack')], u.refused_items
        assert set(u.inputs) == {os.path.abspath(an_input)}, u.inputs                 # never its own outputs
        assert u.admitted == ['2025-04-05', '2025-10-14'] and all(t['passed'] for t in u.tests)
    finally:
        M.hybrid_unit = real
    # a wideband unit whose member holds no passed hybrid refuses before it runs
    os.makedirs(os.path.join(out, '18h_Blue'))
    with open(os.path.join(out, '18h_Blue', 'R075_lsrecon_wb.json'), 'w') as f:
        json.dump({}, f)
    u = _unit(out, 'hybrid', 'Blue', 'R075', lambda u: HS.hybrid_master_unit(u, '18h', 'Blue', 'R075', out))
    assert u.status == 'refused' and '64MHz holds no passed hybrid' in u.reason, (u.status, u.reason)
    u = _unit(out, 'full', 'Full', 'R0', lambda u: HS.hybrid_master_unit(u, '18h', 'Full', 'R0', out))
    assert u.status == 'no-input' and 'no subband hybrid' in u.reason, (u.status, u.reason)
    assert [os.path.basename(p) for p, _c in HS.hybrid_plan(out, '18h', 'Full', 'R0')] == [
        'I_deep_Taper_R0_lsrecon_lsfill_Full.fits', 'I_deep_Taper_R0_lsrecon_lsfill_pbcorr_Full.fits', 'PBdiffuse_deep_Full.fits',
        'R0_hybrid.json']
    assert [os.path.basename(p) for p, _c in HS.hybrid_plan(out, '18h', 'Full', 'R075')] == [   # the map has one writer: R0
        'I_deep_Taper_R075_lsrecon_lsfill_Full.fits', 'I_deep_Taper_R075_lsrecon_lsfill_pbcorr_Full.fits', 'R075_hybrid.json']


def test_builders_do_not_change_a_strong_source():
    """hybrid_unit (18h 46 MHz) and hybrid_full (of two subbands), each from files to files: with large scales of an hourly image that change the flux at
    Cygnus A they refuse; with a smooth sky they pass and record the test; with those of the standing reconstruction the change is recorded. Not here: the
    nights' records, the catalog of the compact sources, the product names' and headers' validation, the other Taper residuals."""
    from unittest import mock
    n, cd = 128, 0.1
    y, x = np.indices((n, n)) - 64.0
    card = dict(CRVAL1=299.868, CRVAL2=40.734, CRPIX1=65, CRPIX2=65, CDELT1=-cd, CDELT2=cd, BMAJ=0.4, BMIN=0.4, BPA=0.0, CRVAL3=47.85e6)
    d = tempfile.mkdtemp(prefix='builders_')
    name = lambda scope: f'{scope}_I_deep_Taper_Robust-0.75_shflux_mdewarp_dewarped_aligned_coadd_LST18h_20250405-20251014_N015.fits'
    bands, real = ('41MHz', '46MHz'), M.bind
    h = fits.Header(card)
    beam = REC.beam_image(h, (n, n))
    taper = 40 * beam + np.random.default_rng(1).normal(0, 0.05, (n, n))
    paths = {s: _write(f'{d}/{name(s)}', taper, **card)['path'] for s in bands + ('Full',)}

    def bind():
        g = dict(real(), ARCHIVE_MASTERS=d, WIDEBANDS=dict(M.WIDEBANDS, Full=bands))
        vars(M).update(g)
        return g

    def tested(path, A, T, F, ok, hdr, *a):
        return dict(small_scale_rel=M.small_scale_rel(M.rd(path), T, ok, hdr), small_scale_caveat=False)

    def write(path, data, h, name, *a):
        fits.writeto(path, data.astype(np.float32), h, overwrite=True)
        fits.setval(path, 'PRODNAME', value=name)
    span = dict(nights=[dict(date='2025-04-05'), dict(date='2025-10-14')])
    level = dict(ratio_by_dec_band={'+40..+90': 0.98, '+10..+40': 1.01}, verdict='pass')
    stand = dict(bind=bind, test_hybrid=tested, _write_product=write, hybrid_span=lambda *a: span, installed_master=lambda lst, s, *a: (paths[s], paths[s]),
                 taper_base=lambda lst, s, v: (paths[s], paths[s], None), coadd_weights=lambda *a: ({b: 0.5 for b in bands}, 'co-add'),
                 _subband_thermnoi=lambda *a: (1.0, 'test'), diffuse_pb_map=lambda *a: (np.ones((n, n)),), stack_refused=lambda *a: 'refused')
    smooth, blob = 5 + 0.02 * x, 100 * np.exp(-0.5 * (x ** 2 + y ** 2) / 6 ** 2)
    try:
        with mock.patch.multiple(M, **stand), mock.patch.object(M.PBA, 'deep_pb_name', lambda *a: 'pb.fits'):
            for s in bands + ('Full',):
                _write(f'{d}/18h/{s}/pb.fits', np.ones((n, n)), **card)
            for wide, hourly, want in ((smooth, True, 'pass'), (blob, True, None), (blob, False, 'caveat')):
                gen = 'lsrecon-v3-horizon-grad' + ('+' + HOUR_GEN if hourly else '')
                for b in bands:
                    wd = f'{d}/run/18h_{b}'
                    model = np.zeros((n, n)); model[64, 64] = 40
                    A = _write(f'{wd}/A.fits', REC.conv_kernel(model, beam, 64, 64) + wide, **card)
                    _write(f'{wd}/R075_lsrecon_model.fits', model, **card); _write(f'{wd}/R075_lsrecon_final_residual.fits', wide, **card)
                    rec = dict(product=dict(path=A['path'], md5=A['md5'], prodname='A'), prior=dict(sky_map='mmode'), generation=gen, test_large_scale_level=level)
                    if hourly:
                        rec['hours'] = [dict(date='2025-05-05', flux_number=dict(scale=0.8))]
                    with open(f'{wd}/R075_lsrecon.json', 'w') as f:
                        json.dump(rec, f)
                    # what the Full reads of a subband: a filled hybrid (here with the large scales in question)
                    p = _write(f'{wd}/sub.fits', taper + wide, **card)
                    with open(f'{wd}/R075_hybrid.json', 'w') as f:
                        json.dump(dict(product=dict(path=p['path'], md5=p['md5'], prodname='sub')), f)
                for scope in ('Full', '46MHz'):
                    try:
                        got = M.hybrid_unit('18h', scope, 'R075', f'{d}/run')
                    except REC.ReconRefusal as e:
                        assert want is None and "does not keep the co-add's flux" in str(e), (scope, e)
                        continue
                    t = got['test_strong_sources']
                    assert t['verdict'] == want and (HOUR_GEN in t['generation']) == hourly and t['rows'][0]['at'] == 'strong source', (scope, want, t)
                    assert not PR.filled_unjudged(json.load(open(f'{d}/run/18h_{scope}/R075_hybrid.json'))), (scope, want)
    finally:
        real()
        shutil.rmtree(d, ignore_errors=True)


class TestHybridMaster(unittest.TestCase):
    def test_all(self):
        for name, fn in sorted(globals().items()):
            if name.startswith('test_') and callable(fn):
                with self.subTest(name):
                    fn()


def test_raw_night_caveats():
    """LSRAWNT and raw_night_caveat (Gregg 2026-11-19): the archived 13h 64 MHz caveat by its text; a ruled 13h 18-59 MHz cell only when
    its stack records (the NoTaper weighting's and its Taper variant's) list nights entered unaligned, the text naming them."""
    import json
    import tempfile
    from astropy.io import fits
    from exopipe.phase3.lib.hybrid.common import TAPER_OF
    M.bind()
    d = tempfile.mkdtemp(prefix='hyb_raw_', dir=os.environ.get('TMPDIR', '/tmp'))
    try:
        v = next(iter(TAPER_OF))
        for b, w, nights in (('18MHz', v, ['2025-05-03']), ('18MHz', TAPER_OF[v], ['2025-04-21', '2025-05-03']),
                             ('23MHz', v, []), ('64MHz', v, [])):
            os.makedirs(os.path.join(d, f'13h_{b}'), exist_ok=True)
            with open(os.path.join(d, f'13h_{b}', f'{w}_stack.json'), 'w') as f:
                json.dump({'nights_raw_admitted': nights}, f)
        raw = M.raw_night_caveats(d, '13h', ['18MHz', '23MHz', '27MHz', '64MHz'], v)
        assert list(raw) == ['18MHz', '64MHz'], raw                       # 23 MHz lists none; 27 MHz has no record
        assert raw['18MHz'].startswith('nights 2025-04-21, 2025-05-03 entered the reconstruction stacks undewarped')
        assert raw['64MHz'] == M.RAW_NIGHT_CAVEAT[('13h', '64MHz')]
        assert M.raw_night_caveats(d, '14h', ['18MHz'], v) == {}
        h = fits.Header()
        M.set_lsrawnt(h, ['18MHz', '64MHz'])
        assert h['LSRAWNT'] == '18MHz,64MHz' and h.comments['LSRAWNT'] == 'undewarped nights in recon stacks (caveat)'
        full = [f'{x}MHz' for x in (18, 23, 27, 32, 36, 41, 46, 50, 55, 59, 64)]
        h = fits.Header()
        M.set_lsrawnt(h, full)
        assert h['LSRAWNT'] == ','.join(full) and h.comments['LSRAWNT'] == ''
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('error')                                # no 'comment will be truncated' warning
            for c in h.cards:
                assert len(str(c)) == 80
    finally:
        import shutil
        shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            n += 1
            print('PASS', name, flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print(f'{n}/{n} PASS')
