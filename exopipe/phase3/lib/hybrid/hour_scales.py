"""The large scales of a subband's reconstruction taken from the hourly images of the co-add's own nights.

WHY. recon.py deconvolves the stack of untapered dirty images with ONE point spread function. The hour's true one changes over the sky
(the array is not flat and the sky turns), which matters little for compact sources but not for structures of tens of degrees: at
55-82 MHz the reconstructions differ from the sky by up to half of its brightness (LST 18h 78 MHz: correlation with the OVRO-LWA m-mode map
0.82, with the hourly image of one night 0.99). The hourly imager of Phase 1 (recipe of ttcalx) predicts the visibilities from its sky model and
has no such error. Approved for the LST hours with a calibrated hour on disk: Gregg 2026-12-31 ("Yes to both.", ledger
R-GREGG-20261231-REPAIR-HYBRIDS-55-82-MHZ-18H-06H-13H-YES-AND-MOSAICS-WAIT-MAKER-DECIDED-WITH-REFACTOR).

WHAT. With s = the co-add's flux scale / the night's, M and R = the untapered hourly image's sky model and residual (mean over the nights
given, each times its s), and B = 1 below hybrid.HYB_U_OUT wavelengths, a cosine to 0 at twice that:
    model    = old model + B (x) P(M - old model)
    residual = old residual + B (x) P(R - old residual)
    image    = residual + model (x) the Master's beam.
P replaces a difference within SOURCE_RADIUS_DEG of a compact source above SOURCE_JY (in either image) by its median in the ring around: the
flux of a source stays the co-add's on every baseline. Without P a source whose flux differs between the two (Taurus A and Virgo A are
partly subtracted in some nights of the co-adds) leaves a blob of 1-2 degrees, up to 3.8 Jy/beam at LST 08h 59 MHz.
The places of the seven strong sources of pairs.py are always among them, whatever is left of the source (with_strong_places).
The old reconstruction is first freed of its false compact sources (pairs.py).
The hybrid takes nothing above HYB_U_OUT from a reconstruction, so all that it takes is now the hourly images'; the smaller scales of the
reconstruction itself keep the depth of the whole stack. The restored point components (for the split beam correction) stay the old ones.
The hourly images are not dewarped: a shift of some arcminutes does not matter at scales of a degree and more.

REFUSED: a night that data_decisions.csv excludes for the subband or that is not among the nights of the co-add; a flux number outside
FLUX_LIMITS or from fewer than hybrid_recon.COMPACT_N_MIN sources; an image on another grid; a large-scale sky that agrees worse than the
old one with the LWA1 survey (not the map the hourly imager starts from) or with the m-mode map, or that leaves more than MAX_LEFT of the
survey's mean brightness unexplained; a blob above MAX_BLOB at a bright source; a compact peak that the co-add does not have (pairs.py);
and all that recon.py's tests refuse.

usage: python3 -m exopipe.phase3.lib.hybrid.hour_scales <old run> <hourly images> <output run> <LST>_<band> [...]
    <old run>/<cell>/      the stacks and the reconstruction (stages stack, recon), read only
    <hourly images>/<LST>_<date>_<MHz>/   <MHz>-I-Deep-NoTaper-Robust{-0.75,-0}-{image,model,residual}.fits and hour.json (start, end)
    <output run>/<cell>/   the stacks as links and the new reconstruction; then `exopipe3 hybrid --out <output run> --stages wideband,hybrid,full`
"""
import glob
import json
import os
import sys

import numpy as np
from astropy.io import fits

from exopipe.common import baseline_limit
from exopipe.phase3.core.products import parse_name
from exopipe.phase3.lib.hybrid import pairs as PR, recon as REC
from exopipe.phase3.lib.hybrid.common import HOUR_GEN as GEN, VARIANT, diag_header, inputs_dir, lowpass, rd
from exopipe.phase3.lib.install.steps_common import md5
from exopipe.phase3.lib.masters import coadd as CFP

FLUX_LIMITS = (0.6, 1.4)
MAX_OFF_HZ = 0.1e6                                # image - co-add: -0.012 MHz in all hours of 2026-12-31; a subband is 4.6 MHz wide
MAX_LEFT = 0.15                                   # rms(image - LWA1 survey x beam) / mean survey: SMOOTH_DEG, elevation above ELEVATION_DEG
#   between the reconstructions without the high-band error (46 MHz, 24 LST hours: at most 0.10) and those with it (69-82 MHz, LST 06h-12h and
#   18h: 0.20 and more), measured 2026-12-31. Not a limit on the correlation: where the sky has little contrast (LST 09h-12h) the survey and the
#   m-mode map themselves correlate at only 0.90-0.95
SMOOTH_DEG, ELEVATION_DEG = 3.0, 25.0
BLOB_RING_DEG, BLOB_ELEVATION_DEG, MAX_BLOB, BLOB_NOTED = (1.0, 1.5), 10.0, 2.0, 0.6     # deg, deg, Jy per Taper beam, the same
SOURCE_JY, SOURCE_RADIUS_DEG, RING_DEG = 20.0, 0.5, 0.9   # a source of 20 Jy that is 30% off leaves less than 0.1 Jy/beam at scales below HYB_U_OUT
STRONG_SEARCH_DEG, SOURCE_SAME_DEG = 0.4, 0.25   # the strong sources of pairs.py are kept as in the co-add whatever is left of them
GRID = ('NAXIS1', 'NAXIS2', 'CRPIX1', 'CRPIX2', 'CDELT1', 'CDELT2')
STACK_FILES = ('{v}_dirty_stack.fits', '{v}_dirty_halfA.fits', '{v}_dirty_halfB.fits', '{v}_psf_stack.fits', '{v}_stack.json')
Refused = REC.ReconRefusal


def distance(h, n):
    """sin(zenith distance) of every pixel."""
    y, x = np.indices((n, n))
    return np.hypot(np.radians((x + 1 - h['CRPIX1']) * h['CDELT1']), np.radians((y + 1 - h['CRPIX2']) * h['CDELT2']))


def flux_number(coadd, hour, mh, lst, band):
    """The co-add's flux scale / the hour's: the median ratio of the background-subtracted aperture sums at the 200 brightest catalogued
    sources (recon.compact_ratio, the measure of the compact-source test); the apertures are wider than the ionosphere's shift of an hour."""
    f = REC.compact_ratio(coadd, hour, mh, lst, band)
    if not (f['n'] >= REC.COMPACT_N_MIN and FLUX_LIMITS[0] <= f['median'] <= FLUX_LIMITS[1]):
        raise Refused(f'{lst} {band}: flux number {f}, limits {FLUX_LIMITS} - REFUSING')
    return dict(scale=f['median'], sources=f['n'], p16=f['p16'], p84=f['p84'])


def agreement(image, sky_map, r, cd):
    """How an image's large scales agree with a sky map x beam: correlation, and the rms of what is left after a free scale and constant,
    relative to the map's mean."""
    k = max(1, int(round(0.3 / cd)))
    m = image.shape[0] // k
    binned = lambda a: np.nan_to_num(a)[:m * k, :m * k].reshape(m, k, m, k).mean((1, 3))
    from scipy.ndimage import gaussian_filter
    a, b = (gaussian_filter(binned(q), SMOOTH_DEG / (cd * k) / 2.3548) for q in (image, sky_map))
    e = binned(r) < np.cos(np.radians(ELEVATION_DEG))
    c = np.polyfit(b[e], a[e], 1)
    left = (a[e] - c[1]) / c[0] - b[e]
    return dict(correlation=round(float(np.corrcoef(a[e], b[e])[0, 1]), 4), left=round(float(left.std() / b[e].mean()), 4))


def hours_of(images, lst, band, v, mh, nights):
    """[(date, folder, image header, {image, model, residual})] of the cell's hourly images; every one admitted."""
    from exopipe.phase3.core import exclusions
    b = band.replace('MHz', '')
    out = []
    for d in sorted(glob.glob(f'{images}/{lst}_*_{b}')):
        date = os.path.basename(d).split('_')[1]
        if date not in nights:
            raise Refused(f'{d}: {date} is not a night of the co-add - REFUSING')
        if exclusions.for_tier('deep').excluded_constituents(lst, band, [date]):
            raise Refused(f'{d}: {date} is excluded for {lst} {band} (data_decisions.csv) - REFUSING')
        rob = VARIANT[v][1]
        paths = {k: f'{d}/{b}-I-Deep-{rob}-{k}.fits' for k in ('image', 'model', 'residual')}
        if not os.path.exists(paths['model']):    # the image of the other weighting has the same sky model
            paths['model'] = f'{d}/{b}-I-Deep-{VARIANT["R075"][1]}-model.fits'
        h, a = fits.getheader(paths['image']), {}
        for k, p in paths.items():
            g, a[k] = fits.getheader(p), rd(p)
            if str(g['DATE-OBS'])[:10] != date or not abs(g['CRVAL3'] - mh['CRVAL3']) < MAX_OFF_HZ or not np.any(np.nan_to_num(a[k])):
                raise Refused(f'{p}: of {g["DATE-OBS"]} at {g["CRVAL3"] / 1e6:.3f} MHz, wanted {date} at {mh["CRVAL3"] / 1e6:.3f}, or blank - REFUSING')
        if any(abs(h[k] - mh[k]) > 1e-9 for k in GRID) or abs((h['CRVAL1'] - mh['CRVAL1'] + 180) % 360 - 180) > 1e-6 or abs(h['CRVAL2'] - mh['CRVAL2']) > 1e-6:
            raise Refused(f'{paths["image"]}: not on the grid of the Master - REFUSING')
        out.append((date, d, h, {k: np.nan_to_num(q) for k, q in a.items()}, paths))
    if not out:
        raise Refused(f'{images}: no hourly image of {lst} {band} - REFUSING')
    if len({baseline_limit.of(h) for _, _, h, _, _ in out}) != 1:
        raise Refused(f'{lst} {band}: hourly images with different shortest baselines - REFUSING')
    return out


def bright_sources(images, blank, cd):
    """[(y, x)] of the peaks above SOURCE_JY of the images (each less its large scales), brightest first, none within SOURCE_RADIUS_DEG of a
    brighter one."""
    a = np.max([np.nan_to_num(i) - lowpass(i, cd, scale=2.0) for i in images], axis=0)
    a[blank] = 0
    y, x = np.nonzero(a > SOURCE_JY)
    order = np.argsort(-a[y, x], kind='stable')
    y, x, out = y[order], x[order], []
    while y.size:
        out.append((int(y[0]), int(x[0])))
        far = np.hypot(y - y[0], x - x[0]) * cd > SOURCE_RADIUS_DEG
        y, x = y[far], x[far]
    return out


def with_strong_places(sources, master, h, cd):
    """sources + the places of pairs.STRONG, at the co-add's peak within STRONG_SEARCH_DEG and above pairs.ELEVATION_DEG, that are not within
    SOURCE_SAME_DEG of one of them. What the subtraction leaves of Cassiopeia A or Cygnus A can be fainter than SOURCE_JY and differ from
    night to night: at LST 08h 64 MHz the remains of Cassiopeia A have 16-25 Jy in the co-add and 49-53 Jy in the image of the one
    night. In the 106 units repaired on 2026-12-31 a place is added in four: this one (both weightings), Cassiopeia A at 18h 55 MHz
    and Taurus A at 07h 55 MHz (Robust 0)."""
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    m, w, k, out = np.nan_to_num(master), WCS(h).celestial, int(STRONG_SEARCH_DEG / cd), list(sources)
    for ra, dec in PR.STRONG:
        x, y = w.world_to_pixel(SkyCoord(ra, dec, unit='deg'))
        if not np.isfinite(x) or min(x, y) < k or max(x, y) > m.shape[0] - k - 2:
            continue
        a = m[int(y) - k:int(y) + k + 1, int(x) - k:int(x) + k + 1]
        if not a.any():
            continue                              # below the horizon or outside the co-add
        j, i = np.unravel_index(np.argmax(a), a.shape)
        p = (int(y) - k + int(j), int(x) - k + int(i))
        if np.hypot(*(np.radians((q + 1 - h[f'CRPIX{n}']) * h[f'CDELT{n}']) for q, n in ((p[1], 1), (p[0], 2)))) > np.cos(np.radians(PR.ELEVATION_DEG)):
            continue                              # at the horizon, where the flux tests do not reach either
        if not any(np.hypot(p[0] - q[0], p[1] - q[1]) * cd < SOURCE_SAME_DEG for q in sources):
            out.append(p)
    return out


def without_sources(d, sources, cd, level=None):
    """d with the pixels within SOURCE_RADIUS_DEG of every source replaced by the median of `level` (d itself when None) in the ring out to
    RING_DEG (outside the patches of all sources). A sky model needs `level` = the model smoothed with the beam: where its flux sits in single
    pixels the median of the model itself is 0 (Hercules A at LST 18h 59 MHz, Robust 0: a plateau of 4 Jy/beam around the source)."""
    d = np.nan_to_num(d)
    level = d if level is None else level
    n = int(np.ceil(RING_DEG / cd))
    patch = np.zeros(d.shape, bool)
    cut = lambda y, x: (slice(max(y - n, 0), y + n + 1), slice(max(x - n, 0), x + n + 1))
    dist = lambda s, y, x: np.hypot(np.arange(s[0].start, min(s[0].stop, d.shape[0]))[:, None] - y, np.arange(s[1].start, min(s[1].stop, d.shape[1])) - x) * cd
    for y, x in sources:
        s = cut(y, x)
        patch[s] |= dist(s, y, x) <= SOURCE_RADIUS_DEG
    out = d.copy()
    for y, x in sources:
        s = cut(y, x)
        r = dist(s, y, x)
        ring = (r > SOURCE_RADIUS_DEG) & (r <= RING_DEG) & ~patch[s]
        out[s][r <= SOURCE_RADIUS_DEG] = np.median(level[s][ring]) if ring.any() else 0.0
    return out


def test_blobs(old, new, sources, h, r, taper_area, name=''):
    """What the new large scales leave at each bright source in what the hybrid takes of the reconstruction, G (x) (new - old), Jy per Taper beam:
    the median within 0.12 deg less the median at BLOB_RING_DEG. A wrong flux shows as a blob of about a degree; a change of the sky's large scales
    is flat over the ring. Refused above MAX_BLOB; the rows above BLOB_NOTED are the ones to look at. Basis (53 cells, 2026-12-31): places without a source
    have an rms of 0.02-0.06 and at most 0.6; without P the bright sources reach 2.4-4.0 (Hercules A, 3C 123), and a P that left a plateau on
    Hercules A gave 4. With P the largest of 4982 values is 0.78 (Virgo A, LST 08h 55 MHz, Robust 0); 99 in 100 are below 0.22."""
    from astropy.wcs import WCS
    cd, w, rows = abs(float(h['CDELT1'])), WCS(h).celestial, []
    d = lowpass(np.nan_to_num(new) - np.nan_to_num(old), cd) * taper_area
    n = int(np.ceil(BLOB_RING_DEG[1] / cd))
    a = np.hypot(*(np.indices((2 * n + 1, 2 * n + 1)) - n)) * cd
    for y, x in sources:
        q = d[y - n:y + n + 1, x - n:x + n + 1]
        if q.shape != a.shape or r[y, x] > np.cos(np.radians(BLOB_ELEVATION_DEG)):
            continue
        c = w.pixel_to_world(x, y)
        rows.append(dict(ra=round(c.ra.deg, 3), dec=round(c.dec.deg, 3), peak_jy_beam=round(float(np.nan_to_num(new)[y, x]), 1),
                         blob_jy_taper_beam=round(float(np.median(q[a <= 0.12]) - np.median(q[(a >= BLOB_RING_DEG[0]) & (a <= BLOB_RING_DEG[1])])), 3)))
    rows.sort(key=lambda t: -abs(t['blob_jy_taper_beam']))
    return judged_blobs(dict(n=len(rows), noted=sum(abs(t['blob_jy_taper_beam']) > BLOB_NOTED for t in rows), rows=rows), name)


def judged_blobs(t, name):
    """A measurement of test_blobs under this code's MAX_BLOB."""
    if not t['rows'] or not abs(t['rows'][0]['blob_jy_taper_beam']) <= MAX_BLOB:
        raise Refused(f'{name}: no place measured, or a blob at a bright source: {t["rows"][:1]}, limit {MAX_BLOB} Jy per Taper beam - REFUSING')
    return dict(t, limit=MAX_BLOB, verdict='pass')


def reconstruction(old, images, out, lst, band, v):
    """The files of stage recon of one unit in out/<cell>, from the old run's and the hourly images; returns the record."""
    REC.bind()
    src, wd = f'{old}/{lst}_{band}', f'{out}/{lst}_{band}'
    ind = inputs_dir(wd)
    with open(f'{wd}/{v}_stack.json') as f:
        srec = json.load(f)
    mfile = f'{ind}/I_deep_NoTaper_{v}_{band}.fits'
    mh, master = fits.getheader(mfile), rd(mfile)
    dropped = srec.get('dirty_nights_dropped') or []
    nights = {n['date'] for n in srec['nights']} - set(dropped)
    n, cd = master.shape[0], abs(float(mh['CDELT1']))
    r, beam = distance(mh, n), REC.beam_image(mh, (n, n))
    conv = lambda m: REC.conv_kernel(m, beam, n // 2, n // 2)
    # the night belongs to the co-add when it is in this weighting's untapered stack or among the Master's constituents: at LST 18h 78 MHz
    # five of the Master's 16 nights have no untapered Robust 0 dirty image
    master_nights = set(CFP._constituent_dates(fits.getheader(REC.installed_master(lst, band, v, True)[0])))
    used = hours_of(images, lst, band, v, mh, nights | master_nights)
    M, R, hours = np.zeros((n, n)), np.zeros((n, n)), []
    for date, d, h, a, paths in used:
        f = flux_number(master, conv(a['model']) + a['residual'], mh, lst, band)
        M += f['scale'] * a['model'] / len(used)
        R += f['scale'] * a['residual'] / len(used)
        with open(f'{d}/hour.json') as fh:
            hour = json.load(fh)
        hours.append(dict(date=date, flux_number=f, start=hour['start'], end=hour['end'], sun_elevation_deg=hour['sun_elevation_deg'],
                          measurement_set=hour['ms'], prior_scale=hour['prior_fit']['scale'], prior_constant_K=hour['prior_fit']['constant_K'], files={k: dict(path=p, md5=md5(p)) for k, p in paths.items()}))
    base, keep, A0, regions = PR.base_of(src, v, master, mh)              # the old reconstruction without its false compact sources
    blank = ~np.isfinite(A0)
    sources = with_strong_places(bright_sources([A0, conv(M) + R], blank, cd), master, mh, cd)
    wide = lambda was, d, level=None: np.nan_to_num(was) + lowpass(without_sources(d, sources, cd, level), cd, scale=2.0)
    dM, dR = M - np.nan_to_num(keep['model']), R - np.nan_to_num(keep['final_residual'])
    model, resid = wide(keep['model'], dM, conv(dM) / beam.sum()), wide(keep['final_residual'], dR)
    new = resid + conv(model)
    new[blank] = np.nan
    resid[blank] = np.nan
    prior, sky, horizon, prec = REC.diffuse_prior(band, ind)
    survey = REC.diffuse_prior(band, ind, sky_map='survey')[0]
    sky &= ~blank
    scale, const = (float(np.mean([h['flux_number']['scale'] * h[k] for h in hours])) for k in ('prior_scale', 'prior_constant_K'))
    REC.SKY_MAPS['one'] = lambda f: (np.ones(12 * 64 ** 2), {})                   # 1 K everywhere: the unit of the fitted constant
    target = scale * prior + const * REC.diffuse_prior(band, ind, sky_map='one')[0]
    rec = dict(base, generation=GEN, hours=hours, prior=prec, prior_fit=dict(scale=scale, constant_K=const, of='the hourly images\' own fits x their flux numbers'),
               base_reconstruction=dict(path=base['product']['path'], md5=base['product']['md5'], generation=base['generation'], prior_fit=base['prior_fit']))
    for k in ('product', 'product_pbcorr', 'test_compact_sources', 'test_large_scale_level'):
        rec.pop(k, None)
    rec['test_large_scale_sky'] = sky_test(lst, band, v, A0, new, prior, survey, r, cd)
    th = fits.getheader(REC.installed_master(lst, band, v, True)[0])
    rec['test_blobs'] = test_blobs(A0, new, sources, mh, r, th['BMAJ'] * th['BMIN'] / (mh['BMAJ'] * mh['BMIN']), f'{lst} {band} {v}')
    rec['pairs'], rec['test_absent_peaks'] = regions, PR.test_absent_peaks(new, master, mh, f'{lst} {band} {v}')
    rec['test_source_flux'] = PR.judged_flux(PR.source_fluxes(new, rd(base['product']['path']), master, mh, regions), f'{lst} {band} {v}')
    rec['test_compact_sources'] = REC.test_compact_sources(new, master, mh, lst, band)
    rec['test_large_scale_level'] = REC.test_large_scale_level(model, target, sky, mh, band)
    rec['baseline_limit'] = list(baseline_limit.of(used[0][2]))
    rec['sources_kept'] = dict(n=len(sources), above_jy_beam=SOURCE_JY, and_the_strong_places=len(PR.STRONG), radius_deg=SOURCE_RADIUS_DEG, ring_deg=RING_DEG)
    for k, a, what in (('model', model, 'sky model, large scales from hourly images, Jy/pixel'), ('clean_residual', keep['clean_residual'], 'image-domain CLEAN residual of the old reconstruction, Jy/beam'),
                       ('compact_restored', keep['compact_restored'], 'restored point (scale-0) CLEAN components, Jy/beam'),
                       ('final_residual', resid, 'residual, large scales from hourly images, Jy/beam')):
        fits.writeto(f'{wd}/{v}_lsrecon_{k}.fits', a.astype(np.float32), diag_header(mh, what), overwrite=True)
    rec['product'] = REC.write_master(new, mh, lst, band, v, wd, rec, srec['span'], dropped)
    rec['product_pbcorr'] = REC.write_pbcorr_split(rec['product'], keep['compact_restored'], band, v, ind, wd, srec['span'])
    REC._dump(rec, f'{wd}/{v}_lsrecon.json')
    return rec


def sky_test(lst, band, v, old, new, prior, survey, r, cd):
    """The large scales against the LWA1 survey (no part of the hourly imaging) and the m-mode map (its start): recorded; refused when
    either agrees worse than with the old reconstruction, or more than MAX_LEFT of the survey is left unexplained."""
    t = {name: dict(old=agreement(old, m, r, cd), new=agreement(new, m, r, cd)) for name, m in (('survey', survey), ('mmode', prior))}
    worse = [k for k in t if not (t[k]['new']['correlation'] >= t[k]['old']['correlation'] and t[k]['new']['left'] <= t[k]['old']['left'])]
    if worse or not t['survey']['new']['left'] <= MAX_LEFT:
        raise Refused(f'{lst} {band} {v}: the large scales agree worse than the old reconstruction\'s with {worse or "no map"}; '
                      f'{t["survey"]["new"]["left"]} of the LWA1 survey left unexplained, limit {MAX_LEFT}: {t} - REFUSING')
    return dict(t, limit=MAX_LEFT, verdict='pass')


def cell(old, images, out, name):
    """Both weightings of a cell: links to the stacks, then the reconstructions. Nothing is left under the cell's name when one is refused."""
    lst, band = name.split('_')
    src, here = os.path.realpath(f'{old}/{name}'), f'{out}/{name}'
    if os.path.exists(here):
        raise Refused(f'{here} exists - REFUSING')
    if os.path.realpath(out) == os.path.realpath(old):
        raise Refused('the output run is the old run - REFUSING')
    os.makedirs(here)
    try:
        link_stacks(src, here)
        said = []
        for v in ('R075', 'R0'):
            t = reconstruction(old, images, out, lst, band, v)
            s = t['test_large_scale_sky']
            said.append(f'{v}: ' + ', '.join(f'{h["date"]} x {h["flux_number"]["scale"]:.3f}' for h in t['hours']) + '; correlation old -> new ' + ', '.join(
                f'{k} {s[k]["old"]["correlation"]} -> {s[k]["new"]["correlation"]}' for k in ('survey', 'mmode')) + f'; compact {t["test_compact_sources"]["median"]:.3f}; level {t["test_large_scale_level"]["verdict"]}')
    except BaseException:
        import shutil
        shutil.rmtree(here)                       # links and this run's own files
        raise
    carry_refusals(old, out, name)
    return f'{name} ' + ' | '.join(said)


def link_stacks(src, here):
    """The stage stack's files of a cell, as links."""
    for p in ['inputs'] + [q.format(v=v) for v in ('R075', 'R0') for q in STACK_FILES] + [f'{t}_{k}' for t in ('T075', 'T0') for k in ('stack.json', 'residual_stack.fits')]:
        if os.path.exists(f'{src}/{p}'):
            os.symlink(os.path.realpath(f'{src}/{p}'), f'{here}/{p}')


def carry_refusals(old, out, name):
    """The recorded refusals of the cell's Taper residual stacks (a unit record of the old run, not a file of the cell), under the output
    run's paths: without them master.stack_refused finds neither the stack nor its refusal, and the hybrid step refuses the cell."""
    for w in ('R075', 'R0'):
        p = f'_records/hybrid/stack.{name}_{w}.json'
        if not os.path.exists(f'{old}/{p}'):
            continue
        with open(f'{old}/{p}') as f:
            r = json.load(f)
        was, now = (os.path.join(os.path.abspath(d), name) + '/' for d in (old, out))
        items = [dict(i, path=now + i['path'][len(was):]) for i in r.get('refused_items') or [] if str(i.get('path')).startswith(was)]
        os.makedirs(f'{out}/_records/hybrid', exist_ok=True)
        with open(f'{out}/{p}', 'w') as f:
            json.dump(dict(status=r.get('status'), reason=r.get('reason'), refused_items=items, taken_from=os.path.abspath(f'{old}/{p}')), f, indent=1)


def link(old, out, name):
    """A cell the hourly images do not reach, taken over from the old run: a folder of links, so a later stage's output replaces the link
    and never the old run's file."""
    src, here = os.path.realpath(f'{old}/{name}'), f'{out}/{name}'
    if os.path.lexists(here) or os.path.realpath(out) == os.path.realpath(old):
        raise Refused(f'{here} exists, or the output run is the old run - REFUSING')
    os.makedirs(here)
    for p in sorted(os.listdir(src)):
        os.symlink(os.path.realpath(f'{src}/{p}'), f'{here}/{p}')
    carry_refusals(old, out, name)
    return f'{name} linked: {len(os.listdir(here))} entries'


def main(argv=None):
    a = sys.argv[1:] if argv is None else list(argv)
    if a[:1] == ['--link']:                       # --link <old run> <output run> <cell> ...
        for name in a[3:]:
            print(link(a[1], a[2], name), flush=True)
        return 0
    if len(a) < 4:
        sys.exit(__doc__)
    bad = 0
    for name in a[3:]:
        try:
            print(cell(a[0], a[1], a[2], name), flush=True)
        except Exception as e:                    # any fault of one cell: the others are still done
            bad += 1
            print(f'{name} REFUSED: {type(e).__name__} {e}', flush=True)
    return 2 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
