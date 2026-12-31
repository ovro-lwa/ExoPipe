#!/usr/bin/env python3
"""The hybrid route, pull request PR-3 (plan/specs/hybrid.md section 4): the recon and wideband stages (lib/hybrid/recon.py,
wideband.py, the content tests in lib/hybrid/tests.py and steps/hybrid.recon_unit / wideband_unit).

Data-free (CI):
  1. the constants bound from the config equal production's (NL 62-80, 828-831 at 4c7098c);
  2. the record content tests: a record of the rule passes every test; each rule broken alone fails its own test (prior fit,
     CLEAN and step convergence, compact sources with the 18 MHz tolerance, the level rule with the caveat scopes, the PSF2x
     registry entry); the wideband record tests likewise (weights, identity, the level only in the caveat scopes);
  3. the recon unit: no stack record = no input; the convergence cascade (NITER and MAXCYC x1 horizon, x3 horizon, x3 elev10,
     each later try told the earlier ones) and a refusal after the last try; a non-convergence refusal stops at once; whatever
     a refused unit wrote is removed; a try equal to an earlier one (--clean-region elev10) is not run again and the last try
     run refuses; a stack whose v2 unit record did not end done refuses; a product changed after its record fails the record test;
  4. the wideband unit: a member without a passed reconstruction refuses.
Cluster parity (not here): 18h 46 MHz R075 and 18h 82 MHz R0 against production's records and products, run by hand on lwacalim07.
Run: python tests/test_hybrid_recon.py   (or under pytest)
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.config import CFG  # noqa: E402
from exopipe.phase3.core import record, validate  # noqa: E402
from exopipe.phase3.lib.hybrid import pairs as PR, recon as REC  # noqa: E402
import exopipe.phase3.lib.hybrid.tests  # noqa: E402,F401
from exopipe.phase3.steps import hybrid as HS  # noqa: E402

TMP = os.path.join(os.environ.get('TMPDIR', tempfile.gettempdir()), 'test_hybrid_recon')


def test_bind_equals_production():
    g = REC.bind()
    want = dict(SCALES=(0, 12, 24, 47), NITER=500000, GAIN=0.1, MGAIN=0.6, BIAS=0.6, AUTOMASK=3.0, AUTOTHRESH=0.5, PATCH=256,
                MAXACT=100000, MAXLOOP=20000, MAXCYC=400, TAU=0.15, STEP_FWHM_DEG=1.0, CG_TOL=1e-6, CG_MAX=3000,
                LFSS_DIR='/lustre/gh/main/catalogs/lwa1_lfss', CATALOGS='/lustre/gh/main/phase3/deep_parent_catalogs_union_20261118T0130',
                LEVEL_LIMITS=(0.5, 1.6), DEC_BANDS=((40, 90), (10, 40), (-10, 10), (-20, -10), (-30, -20)), HYB_SMALL_LIMIT=5e-3,
                CAVEAT_SCOPES=('64MHz', '69MHz', '73MHz', '78MHz', '82MHz', 'Blue', 'Full'), RECON_GEN='lsrecon-v3-horizon-grad',
                ARCHIVE_MASTERS='/lustre/gh/main/phase3/coadd_hour_numbers_v1-20261229/by_name', PRIOR_SCALE_RANGE=(0.5, 2.0),
                PRIOR_SCALE_REL=(0.6, 1.7), PRIOR_SCALE_MASTERS=('ivw-mean-v3', 'fluxcorr-v3-20261229'),
                PRIOR_RMS_FRAC=0.7, COMPACT_TOL=0.10, COMPACT_TOL_LOW=0.20, COMPACT_N_MIN=50, COMPACT_N_SOURCES=200)
    # PRIOR_RMS_FRAC: production has 0.6 (recalibrated 2026-12-27 for the m-mode map at 78 and 82 MHz, recon.test_prior_fit)
    # CATALOGS: production's value, except the parent-catalog union rebuilt on the current Masters (2026-11-18, spec section 7)
    bad = {k: (g[k], v) for k, v in want.items() if g[k] != v}
    assert not bad, bad
    assert REC.NITER == 500000 and REC.SCALES == (0, 12, 24, 47)          # bound as module globals for the ported functions
    assert [c[1:] for c in CFG.hybrid_recon.CASCADE] == [(1, 'horizon'), (3, 'horizon'), (3, 'elev10')]


def _products():
    """Two small files standing in for a record's products: {key: dict(path, md5)}."""
    from exopipe.phase3.lib.install.steps_common import md5
    os.makedirs(TMP, exist_ok=True)
    out = {}
    for k in ('product', 'product_pbcorr'):
        p = os.path.join(TMP, f'{k}.fits')
        with open(p, 'w') as f:
            f.write(k)
        out[k] = dict(path=p, md5=md5(p))
    return out


def _good_record(band='46MHz', w='R075'):
    path, md5, _ants = CFG.hybrid_psf2x.REGISTRY[(band, w)]
    return dict(lst='18h', band=band, weighting=w, generation='lsrecon-v3-horizon-grad', psf2x=path, psf2x_md5=md5,
                test_psf2x=dict(verdict='pass', core_rel_rms=0.05), prior=dict(sky_map='mmode', test_prior_backconversion=dict(median_ratio=1.0, verdict='pass')),
                prior_fit=dict(scale=0.9, rms=0.1, data_rms=1.0, masters=['ivw-mean-v3', 'fluxcorr-v3-20261229']), clean=dict(residual_rms_test_region=0.5, dirty_rms_test_region=2.0),
                step=dict(cg_relative_residual=5e-7), test_compact_sources=dict(n=200, median=0.99),
                test_large_scale_level=dict(ratio_by_dec_band={'+40..+90': 0.98, '+10..+40': 1.01}, verdict='pass'),
                pairs=[], test_absent_peaks=dict(rows=[dict(of_limit=0.3)], limits=PR.peak_limits(), max_of_limit=PR.MAX_EXCESS, verdict='pass'),
                test_source_flux=dict(rows=[dict(of_limit=0.2)], limits=PR.flux_limits(), max_of_limit=PR.MAX_FLUX, verdict='pass'),
                **_products())


def _tests(cls, rec, **ctx):
    os.makedirs(TMP, exist_ok=True)
    p = os.path.join(TMP, 'rec.json')
    with open(p, 'w') as f:
        json.dump(rec, f)
    return {r['name'].split('.', 1)[1]: r['passed'] for r in validate.run(cls, p, **ctx)}


def test_record_content_tests():
    ctx = dict(lst='18h', band='46MHz', weighting='R075')
    got = _tests('hybrid_recon_record', _good_record(), **ctx)
    assert set(got) == {'recon_unit', 'recon_sky_map', 'prior_backconversion', 'psf2x_core', 'prior_fit', 'clean_converged', 'step_converged',
                        'compact_sources', 'large_scale_level', 'false_sources'} and all(got.values()), got

    def only(name, mutate, band='46MHz', w='R075'):
        r = _good_record(band, w)
        mutate(r)
        res = _tests('hybrid_recon_record', r, lst='18h', band=band, weighting=w)
        return [k for k, v in res.items() if not v]
    # 46 MHz: median 0.799, limits 0.479-1.358
    assert only('prior_fit', lambda r: r['prior_fit'].update(scale=1.36)) == ['prior_fit']
    assert only('prior_fit', lambda r: r['prior_fit'].update(scale=0.47)) == ['prior_fit']
    assert only('prior_fit', lambda r: r['prior_fit'].update(scale=0.49)) == []
    assert only('prior_fit', lambda r: r['prior_fit'].update(scale=1.04), band='82MHz') == ['prior_fit']           # limits 0.365-1.035
    assert only('prior_fit', lambda r: r['prior_fit'].update(masters=['ivw-mean-v3', 'fluxcorr-v3'])) == ['prior_fit']  # other Masters
    assert only('prior_fit', lambda r: r['prior_fit'].pop('masters')) == ['prior_fit']
    assert only('prior_fit', lambda r: r['prior_fit'].update(rms=0.65)) == []                       # a right map at 82 MHz: up to 0.63
    assert only('prior_fit', lambda r: r['prior_fit'].update(rms=0.75)) == ['prior_fit']            # a map one hour off at 02h-06h: 0.77 and more
    assert only('clean', lambda r: r['clean'].update(residual_rms_test_region=2.5, dirty_rms_test_region=9.0)) == ['clean_converged']
    assert only('clean', lambda r: r['clean'].update(residual_rms_test_region=1.5, dirty_rms_test_region=1.0)) == ['clean_converged']
    assert only('step', lambda r: r['step'].update(cg_relative_residual=2e-6)) == ['step_converged']
    assert only('compact', lambda r: r['test_compact_sources'].update(median=1.15)) == ['compact_sources']
    assert only('compact', lambda r: r['test_compact_sources'].update(median=1.15), band='18MHz') == []          # 20% at 18 MHz
    assert only('compact', lambda r: r['test_compact_sources'].update(n=49)) == ['compact_sources']
    low = {'+40..+90': 0.98, '+10..+40': 0.4}
    assert only('level', lambda r: r['test_large_scale_level'].update(ratio_by_dec_band=low)) == ['large_scale_level']
    assert only('level', lambda r: r['test_large_scale_level'].update(ratio_by_dec_band=low, verdict='caveat'), band='82MHz', w='R0') == []
    assert only('level', lambda r: r['test_large_scale_level'].update(ratio_by_dec_band=low), band='82MHz', w='R0') == ['large_scale_level']
    assert only('psf', lambda r: r.update(psf2x_md5='0' * 32)) == ['psf2x_core']
    assert only('psf', lambda r: r['test_psf2x'].update(core_rel_rms=0.21)) == ['psf2x_core']
    assert only('backconv', lambda r: r['prior']['test_prior_backconversion'].update(median_ratio=1.00001)) == ['prior_backconversion']
    assert only('unit', lambda r: r.update(generation='lsrecon-v2')) == ['recon_unit']
    for k in ('pairs', 'test_absent_peaks', 'test_source_flux'):
        assert only('false sources', lambda r: r.pop(k)) == ['false_sources'], k
    assert only('map', lambda r: r['prior'].pop('sky_map')) == ['recon_sky_map']                              # a survey unit
    assert only('md5', lambda r: r['product'].update(md5='0' * 32)) == ['recon_unit']                 # changed after the record
    assert only('md5', lambda r: r['product_pbcorr'].update(path=r['product_pbcorr']['path'] + '.gone')) == ['recon_unit']


def test_the_weights_are_those_of_the_co_add():
    """The nights of the installed tapered wideband co-add and their weights, normalized over the members; a night without a table
    of weights or a member without weight refuses."""
    from unittest import mock
    from exopipe.phase3.lib.hybrid import wideband as WB
    from exopipe.phase3.lib.hybrid.recon import ReconRefusal
    asked, table = [], {'41MHz': 1.0, '46MHz': 3.0, '50MHz': 0.0}

    def of(members, missing=()):
        with mock.patch.object(WB, 'installed_master', lambda *a: asked.append(a) or ('/a/co-add.fits', None)), \
                mock.patch.object(WB.PBA, 'constituent_dates', lambda p: ['2025-01-01', '2025-01-02']), \
                mock.patch.object(WB.PBA, 'subband_weights', lambda lst, dates: (dict(table), dates, list(missing))):
            return WB.coadd_weights('18h', 'Green', 'R0', members)
    assert of(['41MHz', '46MHz']) == ({'41MHz': 0.25, '46MHz': 0.75}, 'co-add.fits') and asked == [('18h', 'Green', 'R0', True)]
    for members, missing in ((['41MHz', '50MHz'], ()), (['41MHz', '55MHz'], ()), (['41MHz', '46MHz'], ['2025-01-02'])):
        try:
            of(members, missing)
        except ReconRefusal:
            continue
        raise AssertionError(f'{members} {missing} was not refused')


def test_prior_scale_limits():
    from exopipe.phase3.lib.hybrid.recon import ReconRefusal
    REC.bind()
    M = CFG.hybrid_recon.PRIOR_SCALE_MASTERS
    assert sorted(CFG.hybrid_recon.PRIOR_SCALE_MEDIAN) == sorted({b for b, _w in CFG.hybrid_psf2x.REGISTRY})
    lo, hi = REC.prior_scale_limits('73MHz', M)
    assert abs(lo - 0.6 * 0.711) < 1e-12 and abs(hi - 1.7 * 0.711) < 1e-12
    assert REC.masters_of(dict(MSTRGEN=M[0], FLUXVER=M[1] + ' (LOO power-law smoothing k_b)')) == list(M)
    assert REC.prior_scale_limits('73MHz', None, 'survey') == (0.5, 2.0)                       # reconstructions before 2026-12-27
    for band, masters in (('73MHz', (M[0], 'fluxcorr-v3')), ('73MHz', None), ('90MHz', M)):
        try:
            REC.prior_scale_limits(band, masters)
        except ReconRefusal:
            continue
        raise AssertionError(f'{band} {masters} was not refused')
    good = dict(scale=0.75, rms=0.1, data_rms=1.0)
    REC.test_prior_fit(good, (lo, hi))
    for bad in (dict(good, scale=lo), dict(good, scale=hi), dict(good, scale=float('nan')), dict(good, rms=0.71)):
        try:
            REC.test_prior_fit(bad, (lo, hi))
        except ReconRefusal:
            continue
        raise AssertionError(f'{bad} was not refused')


def test_wideband_record_tests():
    from unittest import mock
    from exopipe.phase3.lib.hybrid import wideband as WB
    with mock.patch.object(WB, 'coadd_weights', lambda lst, scope, v, members: ({b: 0.2 for b in members}, 'co-add.fits')):
        _wideband_record_tests()


def _wideband_record_tests():
    mem = list(CFG.hybrid.WIDEBAND_MEMBERS['Green'])
    good = dict(lst='18h', scope='Green', weighting='R075', weights_of='co-add.fits', subbands=[dict(band=b, weight=0.2) for b in mem],
                test_wideband_identity=dict(verdict='pass', max_rel_err=1e-8, nan_masks_equal=True, prodname_ok=True),
                test_compact_sources=dict(n=200, median=1.01), **_products())
    ctx = dict(lst='18h', scope='Green', weighting='R075', members=mem)
    got = _tests('hybrid_wideband_record', good, **ctx)
    assert set(got) == {'wideband_unit', 'wideband_identity', 'wideband_compact_sources', 'wideband_large_scale_level'} and all(got.values()), got
    bad = json.loads(json.dumps(good))
    bad['subbands'][0]['weight'] = 0.3
    assert [k for k, v in _tests('hybrid_wideband_record', bad, **ctx).items() if not v] == ['wideband_unit']
    bad = json.loads(json.dumps(good))                             # sum 1, but not the co-add's weights; and those of another co-add
    bad['subbands'][0]['weight'], bad['subbands'][1]['weight'] = 0.21, 0.19
    assert [k for k, v in _tests('hybrid_wideband_record', bad, **ctx).items() if not v] == ['wideband_unit']
    assert [k for k, v in _tests('hybrid_wideband_record', dict(good, weights_of='another.fits'), **ctx).items() if not v] == ['wideband_unit']
    bad = json.loads(json.dumps(good))
    bad['product']['md5'] = '0' * 32
    assert [k for k, v in _tests('hybrid_wideband_record', bad, **ctx).items() if not v] == ['wideband_unit']
    bad = json.loads(json.dumps(good))
    bad['test_wideband_identity']['max_rel_err'] = 2e-6
    assert [k for k, v in _tests('hybrid_wideband_record', bad, **ctx).items() if not v] == ['wideband_identity']
    bad = dict(good, test_large_scale_level=dict(ratio_by_dec_band={'+40..+90': 1.0}, verdict='pass'))
    assert [k for k, v in _tests('hybrid_wideband_record', bad, **ctx).items() if not v] == ['wideband_large_scale_level']
    blue = dict(good, scope='Blue', subbands=[dict(band=b, weight=0.2) for b in CFG.hybrid.WIDEBAND_MEMBERS['Blue']])
    bctx = dict(ctx, scope='Blue', members=list(CFG.hybrid.WIDEBAND_MEMBERS['Blue']))
    assert [k for k, v in _tests('hybrid_wideband_record', blue, **bctx).items() if not v] == ['wideband_large_scale_level']   # Blue needs it
    blue['test_large_scale_level'] = dict(ratio_by_dec_band={'+40..+90': 0.45}, verdict='caveat')
    assert all(_tests('hybrid_wideband_record', blue, **bctx).values())


def _unit(out, stage, scope, w, fn):
    run = record.Run('hybrid', ['test'], out, CFG)
    with run.unit(f'{stage}.18h_{scope}_{w}', stage=stage, lst='18h', scope=scope, weighting=w) as u:
        fn(u)
    return u


def test_recon_unit_cascade_and_cleanup():
    out = os.path.join(TMP, 'out')
    shutil.rmtree(out, ignore_errors=True)
    wd = os.path.join(out, '18h_46MHz')
    os.makedirs(wd)
    u = _unit(out, 'recon', '46MHz', 'R075', lambda u: HS.recon_unit(u, '18h', '46MHz', 'R075', out))
    assert u.status == 'no-input' and 'no stack record' in u.reason, (u.status, u.reason)
    with open(os.path.join(wd, 'R075_stack.json'), 'w') as f:
        json.dump(dict(nights=[dict(date='2025-01-01')]), f)
    calls = []
    product = HS.recon_plan(out, '18h', '46MHz', 'R075')[0][0]
    real = REC.recon_variant

    def fake(msg):
        def f(lst, band, v, workdir, psf2x, freq, ni, mc, cr, escalation=()):
            calls.append((ni, mc, cr, len(escalation)))
            open(product, 'w').close()                                     # a partial write the refusal must remove
            raise REC.ReconRefusal(msg)
        return f
    try:
        REC.recon_variant = fake('test_clean_converged FAILED: {...} - REFUSING')
        u = _unit(out, 'recon', '46MHz', 'R075', lambda u: HS.recon_unit(u, '18h', '46MHz', 'R075', out))
        assert u.status == 'refused' and 'test_clean_converged FAILED' in u.reason, (u.status, u.reason)
        assert calls == [(500000, 400, 'horizon', 0), (1500000, 1200, 'horizon', 1), (1500000, 1200, 'elev10', 2)], calls
        assert not os.path.exists(product)
        del calls[:]
        REC.recon_variant = fake('test_compact_sources FAILED: {...} - REFUSING')
        u = _unit(out, 'recon', '46MHz', 'R075', lambda u: HS.recon_unit(u, '18h', '46MHz', 'R075', out))
        assert u.status == 'refused' and 'test_compact_sources' in u.reason and len(calls) == 1, (u.status, calls)
        assert not os.path.exists(product)
        del calls[:]                              # --clean-region elev10: the third try equals the second and is not run again
        REC.recon_variant = fake('test_clean_converged FAILED: {...} - REFUSING')
        base = CFG.hybrid_recon.CLEAN_REGION
        try:
            CFG.hybrid_recon.CLEAN_REGION = 'elev10'
            u = _unit(out, 'recon', '46MHz', 'R075', lambda u: HS.recon_unit(u, '18h', '46MHz', 'R075', out))
        finally:
            CFG.hybrid_recon.CLEAN_REGION = base
        assert u.status == 'refused' and 'test_clean_converged FAILED' in u.reason, (u.status, u.reason)
        assert calls == [(500000, 400, 'elev10', 0), (1500000, 1200, 'elev10', 1)], calls
        del calls[:]                              # a stack whose v2 unit record did not end done is not used
        rd_ = os.path.join(out, '_records', 'hybrid')
        os.makedirs(rd_, exist_ok=True)
        with open(os.path.join(rd_, 'stack.18h_46MHz_R075.json'), 'w') as f:
            json.dump(dict(status='refused', reason='content test failed: hybrid_stack.stack_rules', refused_items=[]), f)
        u = _unit(out, 'recon', '46MHz', 'R075', lambda u: HS.recon_unit(u, '18h', '46MHz', 'R075', out))
        assert u.status == 'refused' and 'ended refused' in u.reason and not calls, (u.status, u.reason, calls)
    finally:
        REC.recon_variant = real
    assert {p for p, _c in HS.recon_plan(out, '18h', '46MHz', 'R075')} == {os.path.join(wd, f) for f in (
        'I_deep_NoTaper_R075_lsrecon_46MHz.fits', 'I_deep_NoTaper_R075_lsrecon_pbcorr_46MHz.fits', 'R075_lsrecon_model.fits',
        'R075_lsrecon_clean_residual.fits', 'R075_lsrecon_compact_restored.fits', 'R075_lsrecon_final_residual.fits', 'R075_lsrecon.json')}


def test_wideband_member_missing_refuses():
    out = os.path.join(TMP, 'out_wb')
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(out)
    u = _unit(out, 'wideband', 'Green', 'R075', lambda u: HS.wideband_unit(u, '18h', 'Green', 'R075', out))
    assert u.status == 'refused' and '41MHz holds no passed reconstruction' in u.reason, (u.status, u.reason)
    assert not any(os.path.exists(p) for p, _c in HS.wideband_plan(out, '18h', 'Green', 'R075'))


class TestHybridRecon(unittest.TestCase):
    def test_all(self):
        for name, fn in sorted(globals().items()):
            if name.startswith('test_') and callable(fn):
                with self.subTest(name):
                    fn()


if __name__ == '__main__':
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            n += 1
            print('PASS', name, flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print(f'{n}/{n} PASS')
