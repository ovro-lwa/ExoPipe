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
T9 a table with a value that is not finite, a band listed twice, a draft or no version refuses; maps of different versions, or
   with and without smearing, are not averaged.
T10 Full: members on two grids, each with its own beam error; Stokes V after I in one process, and I again after V.
T11 the readers: which map a product of a cell is divided by follows from the header of the cell's maps; the cleaned V co-add's
   sibling divides by the Stokes V map.
T12 the divisor of a peak flux: an old map as it is, a new one times the smearing loss; a missing or different loss map refuses.
   The assemblers of the deep and 10-minute catalogs take the map of the search image's own weighting (I Robust -0.75, V Robust 0).
T13 a dewarped subband: its new map = the installed map (with the screen) x new / old; refused without the installed map, or when
   that map carries no screen.
T8 the corrected image: sibling_check passes, the header names the table and says the smearing is not included.
"""
import os
import sys
import tempfile

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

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


def header(n=N):
    """zenith-centered SIN grid of n x n pixels over the same sky"""
    h, c = fits.Header(), (n + 1) / 2
    cd = CD * (N - 1) / (n - 1)
    for k, v in dict(CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=100.0, CRVAL2=37.2, CRPIX1=c, CRPIX2=c, CDELT1=-cd, CDELT2=cd).items():
        h[k] = v
    return h


def sine(n=N):
    """sine of the elevation on that grid, and the pixels well above the horizon"""
    y, x = np.mgrid[0:n, 0:n]
    r2 = ((x - (n - 1) / 2) ** 2 + (y - (n - 1) / 2) ** 2) * np.radians(CD * (N - 1) / (n - 1)) ** 2
    return np.sqrt(np.clip(1 - r2, 0, None)), np.sqrt(r2) < 0.95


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
        import shutil
        from exopipe.phase3.lib.masters import vclean_masters as VC
        tag, vmap = ('new', 'PB_deep_V_50MHz.fits') if emp else ('old', old[0])
        PB.EMPIRICAL_TABLE = ''                 # the readers go by the maps in the cell, not by the environment
        check(f'T11 {tag} names of the cell', sorted(PB.cell_pb_names(cf, '50MHz')) == want_names)
        check(f'T11 {tag} map of each product', [os.path.basename(PB.cell_pb(cf, '50MHz', r, k)) for r, k in (('R0', 'I'), (-0.75, 'I'), ('R0', 'V'))] == [old[0], old[1], vmap])
        shutil.copy(f'{cf}/V_deep_Taper_R0_50MHz.fits', f'{cf}/V_deep_Taper_R0_clean_50MHz.fits')
        VC.write_vclean_sibling(cf, '50MHz')
        ok, why = PB.sibling_check(f'{cf}/V_deep_Taper_R0_clean_pbcorr_50MHz.fits', f'{cf}/V_deep_Taper_R0_clean_50MHz.fits', fits.getdata(f'{cf}/{vmap}'))
        check(f'T11 {tag} cleaned V divided by {vmap}', ok, why)
        data = {f: fits.getdata(f'{cf}/{f}').astype(float) for f in want_names}
        for f, k in ((old[0], 'PB_peak_50MHz.fits'), (old[1], 'PB_peak_R075_50MHz.fits'), (vmap, 'PB_peak_50MHz.fits')):
            check(f'T12 {tag} divisor of a peak, {f}', np.allclose(PB.peak_beam(f'{cf}/{f}'), data[f] * (data[k] if emp else 1), equal_nan=True))
        from exopipe.phase3 import phase3_sb_assemble as SBA, phase3_tenmin_assemble as TMA
        SBA.COADD_SB, SBA._pb_cache = os.path.dirname(os.path.dirname(cf)), {}
        TMA.coadd_root = lambda: SBA.COADD_SB
        px = int(np.argwhere(up)[len(np.argwhere(up)) // 5][1]), int(np.argwhere(up)[len(np.argwhere(up)) // 5][0])
        ra, dec = WCS(fits.getheader(f'{cf}/{old[0]}')).celestial.pixel_to_world_values(*px)
        for st, f in (('I', old[1]), ('V', vmap)):
            want_v = float(PB.peak_beam(f'{cf}/{f}')[px[1], px[0]])
            got = SBA.pb_at('09h', '50MHz', ra, dec, st)
            SBA._pb_cache.clear()
            got2 = TMA.pb_at('wb', '09h', '50MHz', ra, dec, st)
            SBA._pb_cache.clear()
            check(f'T12 {tag} catalog divisor, Stokes {st} from {f}', np.isclose(got, want_v) and np.isclose(got2, want_v), f'{got:.4f} {got2:.4f} {want_v:.4f}')
        from exopipe.phase3.lib.masters import tests as MT
        from exopipe.phase3.lib.search import tier_sublst as TS
        for f in want_names:
            for t in (MT.both_maps, MT.three_factor_cards, MT.values):
                r = t(f'{cf}/{f}')
                check(f'T13 {tag} content test {t.__name__}, {f}', r[0] and (t is not MT.both_maps or r[1] == len(want_names)), str(r))
        for f in sorted(x for x in os.listdir(cf) if '_pbcorr' in x):
            r = MT.sibling_check(f'{cf}/{f}')
            check(f'T13 {tag} content test of {f}', r[0] and r[1] > 0 and (not f.startswith('V_') or f'x {vmap}' in r[2]), str(r))
        check(f'T13 {tag} inputs of a 10-minute search', [os.path.basename(x) for x in TS._coadd_inputs(os.path.dirname(cf), '50MHz')][3:-2]
              == ([old[0], vmap, 'PB_peak_50MHz.fits', 'PB_peak_R075_50MHz.fits'] if emp else [old[0]]))
        if emp:
            for f, key, val in (('PB_deep_V_50MHz.fits', 'PBSTOKES', 'I'), ('PB_peak_50MHz.fits', 'PBSMEAR', False), (old[0], 'PBCHROM', 'bs-sqbp-v1')):
                h0 = fits.getheader(f'{cf}/{f}')
                with fits.open(f'{cf}/{f}', mode='update') as hd:
                    hd[0].header[key] = val
                r = MT.three_factor_cards(f'{cf}/{f}')
                check(f'T13 {f} with {key} = {val!r} fails', not r[0], str(r))
                fits.update(f'{cf}/{f}', fits.getdata(f'{cf}/{f}'), h0)
            os.rename(f'{cf}/{vmap}', f'{cf}/away')
            r = MT.both_maps(f'{cf}/{old[0]}')
            check('T13 a missing Stokes V map fails', not r[0] and vmap in r[2], str(r))
            os.rename(f'{cf}/away', f'{cf}/{vmap}')
        PB.EMPIRICAL_TABLE = emp
        if emp:
            with fits.open(f'{cf}/PB_peak_50MHz.fits', mode='update') as hd:
                hd[0].header['PBRESID'] = 'other'
            check('T12 a loss map of another version refuses', refuses(lambda: PB.peak_beam(f'{cf}/{vmap}')))
            os.remove(f'{cf}/PB_peak_50MHz.fits')
            check('T12 a missing loss map refuses', refuses(lambda: PB.peak_beam(f'{cf}/{old[0]}')))
    check('T7 V map differs from the I map', np.allclose(fits.getdata(f'{cf}/PB_deep_V_50MHz.fits')[up], 0.9 * fits.getdata(f'{cf}/{old[0]}')[up], rtol=1e-5))

    PB.EMPIRICAL_TABLE = table('good.csv')         # a cell whose installed products carry its own dewarp (MDWARP)
    ocf, ncf = f'{tmp}/dw_old/09h_50MHz/coadd_final', f'{tmp}/dw_new/09h_50MHz/coadd_final'
    os.makedirs(ocf), os.makedirs(ncf)
    hd = hm.copy()
    hd['MDWARP'] = True
    hd['BMAJ'] = hd['PBBMAJ'] = 0.3                 # the beam of the maps written in T7
    screen = 1 + 0.01 * l                          # stands for the resampling of the installed map by the screen of the cell
    fits.writeto(f'{ocf}/PB_deep_50MHz.fits', fits.getdata(f'{tmp}/old/09h_50MHz/coadd_final/PB_deep_50MHz.fits') * screen, hd)
    for v in ('I_deep_Taper_R0', 'V_deep_Taper_R0'):
        fits.writeto(f'{ncf}/{v}_50MHz.fits', fits.getdata(master), hd)
    n, _, errs = PM.do_cell(f'{tmp}/dw_new', '09h_50MHz')
    check('T13 a dewarped cell without the installed maps refuses', n == 0 and len(errs) == 2 and not [f for f in os.listdir(ncf) if f.startswith('PB_')])
    n, _, errs = PM.do_cell(f'{tmp}/dw_new', '09h_50MHz', f'{tmp}/dw_old')
    for f in ('PB_deep_50MHz.fits', 'PB_deep_V_50MHz.fits'):
        got, plain = fits.getdata(f'{ncf}/{f}'), fits.getdata(f'{tmp}/new/09h_50MHz/coadd_final/{f}')
        k = up & (model['50MHz'] > 0.05)
        check(f'T13 {f} keeps the screen', n == 2 and not errs and np.allclose(got[k], (plain * screen)[k], rtol=1e-3), str(errs))
    ok, why = PB.sibling_check(f'{ncf}/V_deep_Taper_R0_pbcorr_50MHz.fits', f'{ncf}/V_deep_Taper_R0_50MHz.fits', fits.getdata(f'{ncf}/PB_deep_V_50MHz.fits'))
    check('T13 sibling of a dewarped cell', ok, why)
    hd['PBBMAJ'] = 0.25
    fits.writeto(f'{ocf}/PB_deep_50MHz.fits', fits.getdata(f'{ocf}/PB_deep_50MHz.fits'), hd, overwrite=True)
    check('T13 an installed map of another beam size refuses', PM.do_cell(f'{tmp}/dw_new', '09h_50MHz', f'{tmp}/dw_old')[0] == 0)
    hd['PBBMAJ'] = 0.3
    del hd['MDWARP']
    fits.writeto(f'{ocf}/PB_deep_50MHz.fits', fits.getdata(f'{ocf}/PB_deep_50MHz.fits'), hd, overwrite=True)
    n, _, errs = PM.do_cell(f'{tmp}/dw_new', '09h_50MHz', f'{tmp}/dw_old')
    check('T13 an installed map without a screen refuses', n == 0 and len(errs) == 2)

    PB.EMPIRICAL_TABLE = table('noblur.csv', blur='')
    check('T4 a table without the blur refuses', refuses(lambda: PB.peak_gain_map('50MHz', '09h', master, h, (N, N))))
    PB.EMPIRICAL_TABLE = table('gap.csv', drop=('50MHz',))
    check('T6 a missing band refuses', refuses(lambda: get('50MHz')) and refuses(lambda: get('Green')))
    PB.EMPIRICAL_TABLE = f'{tmp}/none.csv'
    check('T6 a missing table refuses', refuses(lambda: get('50MHz')))
    PB.EMPIRICAL_TABLE = table('mixed.csv', version=lambda i: f'v{i % 2}')
    check('T6 mixed versions refuse', refuses(lambda: get('Green')))
    for name, kw in (('nan', dict(blur='nan')), ('a negative blur', dict(blur=-1)), ('no version', dict(version=lambda i: '')),
                     ('a draft', dict(version=lambda i: 'v1-draft'))):
        PB.EMPIRICAL_TABLE = table(f'bad_{name.split()[-1]}.csv', **kw)
        check(f'T9 {name} refuses', refuses(lambda: get('50MHz')))
    good = table('good.csv')
    lines = open(good).read().splitlines()
    for name, more in (('twice', lines[1]), ('nan_a', '73MHz,nan,0.1,v-test,6')):
        with open(f'{tmp}/{name}.csv', 'w') as f:
            f.write('\n'.join(lines + [more]) + '\n')
        PB.EMPIRICAL_TABLE = f'{tmp}/{name}.csv'
        check(f'T9 {name} refuses', refuses(lambda: get('50MHz')))
    PB.EMPIRICAL_TABLE = table('draft_ok.csv', version=lambda i: 'v1-draft')
    os.environ['P3_PB_DRAFT_OK'] = '1'
    check('T9 a draft on request', get('50MHz')[1]['residual_pb'] == 'v1-draft')
    del os.environ['P3_PB_DRAFT_OK']
    old_h, new_h, new2 = ({'PBRESID': 'r2'}, {'PBRESID': 'v-test', 'PBSMEAR': False}, {'PBRESID': 'v2', 'PBSMEAR': False})
    check('T9 one beam', not refuses(lambda: PB.same_beam([new_h, dict(new_h)], 'x')) and not refuses(lambda: PB.same_beam([old_h, old_h], 'x')))
    check('T9 different beams refuse', all(refuses(lambda: PB.same_beam(p, 'x')) for p in ([old_h, new_h], [new_h, new2])))

    nb = 151                                    # the Full grid is the Blue one, finer than those of Red and Green
    every = list(cfg.ALL_SUBBANDS)
    coef.update({sb: (0.3 + 0.02 * i, -0.1 - 0.01 * i) for i, sb in enumerate(every) if sb not in green})
    power = {sb: 1.5 + 0.05 * i for i, sb in enumerate(every)}
    for sb in every:
        n = nb if sb in cfg.SUBBAND_BANDS['Blue'] else N
        sn, un = sine(n)
        for name, f, c in ((f'PB_{sb}_deep.fits', 1.0, None), (f'PB_{sb}_deep_V.fits', 0.9, 'V')):
            hh = header(n)
            if c:
                hh['PBSTOKES'] = c
            fits.writeto(f'{tmp}/{name}', (f * sn ** power[sb]).astype(np.float32), hh, overwrite=True)
    fits.writeto(PB._bin_path('73MHz', 0, tmp), np.ones((nb, nb), np.float32), header(nb))
    with open(f'{tmp}/all.csv', 'w') as f:
        f.write('band,a,b,version,blur_arcmin\n' + ''.join(f'{sb},{coef[sb][0]},{coef[sb][1]},v-all,6\n' for sb in every))
    PB.EMPIRICAL_TABLE = f'{tmp}/all.csv'
    PB._DEEP_CACHE.clear()
    weights.update({sb: 1.0 + 0.3 * i for i, sb in enumerate(every)})
    sn, _ = sine(nb)
    ws = sum(weights[sb] for sb in every)
    want = sum(weights[sb] * sn ** power[sb] * np.exp(coef[sb][0] * (sn - 1) + coef[sb][1] * (sn * sn - 1)) for sb in every) / ws
    high = sn > 0.4
    fi, mi = get('Full')
    fv, mv = get('Full', stokes='V')
    fi2, _ = get('Full')
    check('T10 Full, every member its own error', np.allclose(fi[high], want[high], rtol=2e-3) and mi['residual_pb'] == 'v-all', f'{np.max(np.abs(fi[high] / want[high] - 1)):.1e}')
    check('T10 V after I', np.allclose(fv[high], 0.9 * fi[high], rtol=1e-5) and mv['stokes'] == 'V')
    check('T10 I after V', np.array_equal(fi, fi2))
    import shutil
    shutil.rmtree(tmp)
    print(f'{len(FAILED)} failed')
    return 1 if FAILED else 0


if __name__ == '__main__':
    sys.exit(main())
