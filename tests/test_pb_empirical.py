#!/usr/bin/env python3
"""Tests of the empirical primary beam (R-GREGG-20261229-FLUX-SCALE-AND-PRIMARY-BEAM-REDESIGN-APPROVED): data-free, small maps in
a temporary directory, a few seconds.

    /opt/devel/pipeline/envs/py38_orca_nkosogor/bin/python3 tests/test_pb_empirical.py

T1 without a table the three factors are what they were (model x smearing x slope), and no Stokes V beam is given out.
T2 with a table: model x exp(a (s - 1) + b (s^2 - 1)) at every pixel, 1 at the field center, no smearing in the map.
T3 a wideband map is the weighted mean of members that each carry their OWN beam error.
T4 the smearing map uses the sine of the angle and the real size of a source (beam and blur in quadrature): a closed value,
   below the old factor's loss, 1 at the center; a table without the blur refuses.
T5 Stokes V reads the V map only; a missing map, an I map under the V name, a 10-minute bin and a missing table refuse.
T6 a missing table or band refuses; members of different versions refuse.
T7 the maps a cell gets (pbcorr_masters.do_cell): I maps without smearing, one V map, the peaks' map, and every sibling divided by
   the right one; without a table the two maps of before; smearing_in_map gives 1 for the new maps, the old factor for the old.
T8 the corrected image: sibling_check passes, the header names the table and says the smearing is not included.
"""
import os
import sys
import tempfile

import numpy as np
from astropy.io import fits

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TMP = tempfile.mkdtemp(prefix='pb_empirical_')
os.environ['P3_PB_LIBRARY'] = TMP              # read at import: the maps of this test, never the production library
from exopipe.common import phase2_config as cfg          # noqa: E402
from exopipe.phase3.lib.masters import pb_apply as PB     # noqa: E402

N, CD = 101, 1.1
FAILED = []


def check(name, ok, note=''):
    print(('PASS ' if ok else 'FAIL ') + name + (f'  {note}' if note else ''))
    if not ok:
        FAILED.append(name)


def refuses(fn, exc=RuntimeError):
    try:
        fn()
    except exc:
        return True
    return False


def header():
    h = fits.Header()
    for k, v in dict(CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=100.0, CRVAL2=37.2, CRPIX1=51.0, CRPIX2=51.0, CDELT1=-CD,
                     CDELT2=CD).items():
        h[k] = v
    return h


def main():
    tmp = TMP
    green = list(cfg.SUBBAND_BANDS['Green'])
    yy, xx = np.mgrid[0:N, 0:N]
    l, m = np.radians((xx - 50) * CD), np.radians((yy - 50) * CD)
    s = np.sqrt(np.clip(1 - l * l - m * m, 0, None))
    up = np.hypot(l, m) < 0.95
    model = {sb: np.where(up, s ** (1.5 + 0.1 * i), 0).astype(np.float32) for i, sb in enumerate(green)}
    for sb in green:
        fits.writeto(f'{tmp}/PB_{sb}_deep.fits', model[sb], header())
        hv = header()
        hv['PBSTOKES'] = 'V'
        fits.writeto(f'{tmp}/PB_{sb}_deep_V.fits', 0.9 * model[sb], hv)
    master = f'{tmp}/master.fits'
    hm = header()
    hm['BMAJ'], hm['RESTFRQ'] = 0.25, float(cfg.SUBBAND_FREQ_HZ['50MHz']['center'])
    fits.writeto(master, np.where(up, 1.0, np.nan).astype(np.float32), hm)
    coef = {sb: (0.4 + 0.05 * i, -0.2 - 0.02 * i) for i, sb in enumerate(green)}

    def table(name, version=lambda i: 'v-test', drop=(), blur=6.0):
        with open(f'{tmp}/{name}', 'w') as f:
            f.write('band,a,b,version,blur_arcmin\n')
            for i, sb in enumerate(green):
                if sb not in drop:
                    f.write(f'{sb},{coef[sb][0]},{coef[sb][1]},{version(i)},{blur}\n')
        return f'{tmp}/{name}'
    weights = dict(zip(green, (1.0, 2.0, 3.0, 4.0, 5.0)))
    PB.constituent_dates = lambda p: ['2025-01-01']
    PB.subband_weights = lambda lst, dates, category='deep': ({b: weights.get(b, 0.0) for b in cfg.ALL_SUBBANDS}, dates, [])
    PB.residual_band_slope = lambda band: (-0.001, 'slope-test')
    get = lambda scope, **k: PB.wideband_pb(scope, '09h', master, pb_dir=tmp, **k)      # noqa: E731
    gain = {sb: np.exp(coef[sb][0] * (s - 1) + coef[sb][1] * (s * s - 1)) for sb in green}
    h = header()

    PB.EMPIRICAL_TABLE = ''
    pb, meta = get('50MHz')
    nu = float(cfg.SUBBAND_FREQ_HZ['50MHz']['center'])
    old = model['50MHz'] * np.nan_to_num(PB.chromatic_gain(h, (N, N), nu, 0.25)[0], nan=1.0) * np.exp(-0.001 * PB._grid_theta_deg(h, (N, N))[0])
    check('T1 three factors unchanged', np.allclose(pb[up], old[up], rtol=1e-5) and meta['chromatic'] == PB.CHROM_VERSION)
    check('T1 no V beam without a table', refuses(lambda: get('50MHz', stokes='V')))
    check('T1 names', PB.deep_pb_name('Red', 'R0', 'V') == 'PB_deep_Red.fits')

    PB.EMPIRICAL_TABLE = table('good.csv')
    pb, meta = get('50MHz')
    check('T2 model x fitted error', np.allclose(pb[up], (model['50MHz'] * gain['50MHz'])[up], rtol=1e-5))
    check('T2 center 1, no smearing', abs(pb[50, 50] - 1) < 1e-6 and meta['chromatic'] == '' and meta['residual_pb'] == 'v-test')
    wide, _ = get('Green')
    want = sum(weights[b] * model[b] * gain[b] for b in green) / sum(weights.values())
    check('T3 members carry their own error', np.allclose(wide[up], want[up], rtol=1e-5))

    g = PB.smearing_gain(h, (N, N), nu, 0.25)
    x = np.sqrt(np.log(2)) * 96e3 / nu * np.degrees(np.hypot(l, m)[50, 80]) / 0.25
    from math import erf, pi, sqrt
    check('T4 closed value', abs(g[50, 80] - sqrt(pi) / 2 / x * erf(x)) < 1e-6 and g[50, 50] == 1)
    check('T4 loss below that of the angle itself', g[50, 90] > PB.chromatic_gain(h, (N, N), nu, 0.25)[0][50, 90])
    pk = PB.peak_gain_map('50MHz', '09h', master, h, (N, N))
    check('T4 peak map of a subband', np.allclose(pk[up], PB.smearing_gain(h, (N, N), nu, np.hypot(0.25, 0.1))[up], rtol=1e-5))
    check('T4 a broader source loses less', bool(np.all(pk[up] >= g[up])) and pk[50, 90] > g[50, 90] + 1e-3)
    wb = PB.peak_gain_map('Green', '09h', master, h, (N, N))
    lo, hi = (PB.smearing_gain(h, (N, N), float(cfg.SUBBAND_FREQ_HZ[b]['center']), np.hypot(0.25 * nu / float(cfg.SUBBAND_FREQ_HZ[b]['center']), 0.1))
              for b in ('41MHz', '59MHz'))
    check('T4 wideband peak map between its members', bool(np.all(wb[up] >= np.minimum(lo, hi)[up] - 1e-6) and np.all(wb[up] <= np.maximum(lo, hi)[up] + 1e-6)))

    v, meta = get('50MHz', stokes='V')
    check('T5 V map x fitted error', np.allclose(v[up], (0.9 * model['50MHz'] * gain['50MHz'])[up], rtol=1e-5) and meta['stokes'] == 'V')
    check('T5 names', PB.deep_pb_name('Red', 'R0', 'V') == 'PB_deep_V_Red.fits' and PB.deep_pb_name('Red', 'R075') == 'PB_deep_R075_Red.fits')
    check('T5 a 10-minute V beam refuses', refuses(lambda: get('50MHz', stokes='V', binidx=1)))
    check('T5 unknown Stokes refuses', refuses(lambda: get('50MHz', stokes='Q'), ValueError))
    os.remove(f'{tmp}/PB_46MHz_deep_V.fits')
    check('T5 a missing V map refuses', refuses(lambda: get('46MHz', stokes='V')))
    fits.writeto(f'{tmp}/PB_46MHz_deep_V.fits', model['46MHz'], header())
    check('T5 an I map under the V name refuses', refuses(lambda: get('46MHz', stokes='V')))

    corr = f'{tmp}/master_pbcorr.fits'
    pb, meta = get('50MHz')
    PB.apply_pbcorr(master, pb, corr, meta=meta)
    ok, why = PB.sibling_check(corr, master, pb)
    hc = fits.getheader(corr)
    check('T8 sibling and header', ok and hc['PBRESID'] == 'v-test' and 'NOT' in hc.comments['PBRESID'] and 'PBCHROM' not in hc and hc['PBSTOKES'] == 'I', why)

    from exopipe.phase3.lib.masters import pbcorr_masters as PM
    for emp in ('', PB.EMPIRICAL_TABLE):
        PB.EMPIRICAL_TABLE = emp
        cf = f'{tmp}/{"new" if emp else "old"}/09h_50MHz/coadd_final'
        os.makedirs(cf)
        for i, v in enumerate(('I_deep_Taper_R0', 'I_deep_Taper_R075', 'V_deep_Taper_R0')):
            hh = hm.copy()
            hh['BMAJ'] = (0.3, 0.2, 0.3)[i]
            fits.writeto(f'{cf}/{v}_50MHz.fits', fits.getdata(master), hh)
        n, skipped, errs = PM.do_cell(os.path.dirname(os.path.dirname(cf)), '09h_50MHz')
        names = sorted(f for f in os.listdir(cf) if f.startswith('PB_'))
        old = ['PB_deep_50MHz.fits', 'PB_deep_R075_50MHz.fits']
        want_names = sorted(old + (['PB_deep_V_50MHz.fits', 'PB_peak_50MHz.fits', 'PB_peak_R075_50MHz.fits'] if emp else []))
        check(f'T7 {"new" if emp else "old"} maps of a cell', n == 3 and not errs and names == want_names, f'{names} {errs}')
        for v, m in (('I_deep_Taper_R0', old[0]), ('I_deep_Taper_R075', old[1]), ('V_deep_Taper_R0', 'PB_deep_V_50MHz.fits' if emp else old[0])):
            ok, why = PB.sibling_check(f'{cf}/{v}_pbcorr_50MHz.fits', f'{cf}/{v}_50MHz.fits', fits.getdata(f'{cf}/{m}'))
            check(f'T7 {"new" if emp else "old"} {v} / {m}', ok, why)
        ph = fits.getheader(f'{cf}/{old[1]}')
        c = PB.smearing_in_map(ph, (N, N), '50MHz')
        check(f'T7 {"new" if emp else "old"} smearing in the map', bool(np.all(c == 1)) if emp else np.allclose(c[up], PB.chromatic_gain(ph, (N, N), nu, 0.2)[0][up]))
    check('T7 V map differs from the I map', np.allclose(fits.getdata(f'{cf}/PB_deep_V_50MHz.fits')[up], 0.9 * fits.getdata(f'{cf}/{old[0]}')[up], rtol=1e-5))

    PB.EMPIRICAL_TABLE = table('noblur.csv', blur='')
    check('T4 a table without the blur refuses', refuses(lambda: PB.peak_gain_map('50MHz', '09h', master, h, (N, N))))
    PB.EMPIRICAL_TABLE = table('gap.csv', drop=('50MHz',))
    check('T6 a missing band refuses', refuses(lambda: get('50MHz')) and refuses(lambda: get('Green')))
    PB.EMPIRICAL_TABLE = f'{tmp}/none.csv'
    check('T6 a missing table refuses', refuses(lambda: get('50MHz')))
    PB.EMPIRICAL_TABLE = table('mixed.csv', version=lambda i: f'v{i % 2}')
    check('T6 mixed versions refuse', refuses(lambda: get('Green')))
    import shutil
    shutil.rmtree(tmp)
    print(f'{len(FAILED)} failed')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
