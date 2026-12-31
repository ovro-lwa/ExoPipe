"""False compact sources of a reconstruction: rows of components of opposite sign that the data do not contain.

WHY. recon.idclean's image is model (x) restoring beam + (dirty image - model (x) PSF). The restoring beam is a Gaussian and responds to
structure finer than the longest baseline; the PSF does not. Components of opposite sign one or two pixels apart can therefore grow without
limit: the residual stays small and the image gets a row of false sources. Survey of 2026-12-31 (720 subband reconstructions, 24 LST hours):
72 of the 432 Robust -0.75 images incl. widebands differ from the co-add by more than 100 Jy/beam at a place where most co-adds have nothing, at worst
2279 Jy/beam (LST 18h 59 MHz). The filled hybrids and the mosaics take only scales above hybrid.HYB_U_OUT wavelengths from a reconstruction
and hold no such source, but the rows leave up to about 1 Jy/beam in them.

WHAT. A region is every connected set of opposite neighbors (min(highest, -lowest) component within BOX pixels above PAIR_JY), grown by GROW
pixels. It is made again where the image has compact structure (scales below SCALE pixels) that the co-add does not have AND that comes from what
the PSF does not see: image - co-add and model (x) (beam - PSF) of the same sign, both above the largest of UNSEEN = (times the co-add's noise,
times the co-add's largest value within 3 pixels, within NEAR_BEAMS beam widths). Its components are taken out of the model, their response
model (x) PSF goes back to the residual, and the region is CLEANed again there with POSITIVE components only, which cannot form such a row (a row
can run through a real source: Virgo A at LST 07h 18 MHz). Model (x) PSF + residual is unchanged: nothing that the data hold is lost, and a
region made again without need only has its sources CLEANed a second time.

TEST (absent_peaks). The largest compact difference reconstruction - co-add, both signs, above ELEVATION_DEG, in units of the largest of EXCESS:
times the noise, times the co-add within 3 pixels, within NEAR_BEAMS beam widths, within FAR_DEG. Refused above MAX_EXCESS of these units, fixed on a
pilot of 43 units before the run over all 720: the false rows are at 2-3000 units; after the correction at most 0.86, sidelobes of a bright source
(Hercules A at 5-10 deg) that the dirty stack itself holds and the co-add of deconvolved nights does not.

usage: python3 -m exopipe.phase3.lib.hybrid.pairs <old run> <output run> <LST>_<band> [...]
    cells that no hourly image reaches (hour_scales does the same to its base): the stacks as links, the reconstruction corrected; a cell in
    which no region is found is linked as it is
"""
import json
import os
import shutil
import sys

import numpy as np
from astropy.io import fits

from exopipe.phase3.lib.hybrid.common import diag_header, inputs_dir, rd

BOX, PAIR_JY, GROW, SCALE, ELEVATION_DEG = 7, 2.0, 4, 25, 10.5
NEAR_BEAMS, FAR_DEG = 4.0, 4.0
UNSEEN, EXCESS = (5.0, 0.5, 0.03, 0.0), (60.0, 1.0, 0.15, 0.05)       # x noise, x co-add within 3 pixels, within NEAR_BEAMS, within FAR_DEG
MAX_EXCESS = 1.0
GAIN, STOP_NOISE, MAX_COMPONENTS = 0.1, 3.0, 50000
FILES = {'model': 'sky model without components that the PSF does not see, Jy/pixel', 'final_residual': 'dirty stack - model (x) PSF, Jy/beam',
         'clean_residual': 'image-domain CLEAN residual, Jy/beam', 'compact_restored': 'restored point (scale-0) CLEAN components, Jy/beam'}


def compact(a):
    from scipy.ndimage import uniform_filter
    return a - uniform_filter(a, SCALE)


def noise(master):
    """The noise of the co-add's compact structure, Jy/beam: 1.4826 x the median |value| of the image less its scales above SCALE pixels."""
    m = np.nan_to_num(master)
    return float(1.4826 * np.median(np.abs(compact(m)[m != 0])))


def allowed(master, h, times):
    """The limit at every pixel: the largest of times[0] x noise and times[1:] x the co-add's largest |value| within 3 pixels, within NEAR_BEAMS beam
    widths and within FAR_DEG (squares)."""
    from scipy.ndimage import maximum_filter
    m, cd = np.abs(np.nan_to_num(master)), abs(float(h['CDELT1']))
    reach = (3, int(np.ceil(NEAR_BEAMS * float(h['BMAJ']) / cd)), int(FAR_DEG / cd))
    return np.max([np.full(m.shape, times[0] * noise(master))] + [t * maximum_filter(m, 2 * k + 1) for t, k in zip(times[1:], reach)], axis=0)


def regions_of(K, R, P, beam, master, h):
    """(mask of the regions to make again, what was measured in each); K, R = the model and its residual."""
    from scipy.ndimage import binary_dilation, find_objects, label, maximum_filter, minimum_filter
    from exopipe.phase3.lib.hybrid.recon import conv_kernel
    n = K.shape[0]
    lab, _ = label(binary_dilation(np.minimum(maximum_filter(K, BOX), -minimum_filter(K, BOX)) > PAIR_JY, iterations=GROW))
    restored, M = conv_kernel(K, beam, n // 2, n // 2), np.nan_to_num(master)
    U, e = compact(restored - conv_kernel(K, P)), compact(np.where(M == 0, 0, restored + R - M))
    e = np.where(U * e > 0, np.sign(e) * np.minimum(np.abs(U), np.abs(e)), 0)          # in the image, not in the co-add, not seen by the PSF
    score, take, found = np.abs(e) / allowed(master, h, UNSEEN), np.zeros(K.shape, bool), []
    for i, w in enumerate(find_objects(lab)):
        q = lab[w] == i + 1
        k = np.unravel_index(np.argmax(np.where(q, score[w], 0)), q.shape)
        if score[w][k] > 1:
            take[w] |= q
            found.append(dict(y=int(w[0].start + k[0]), x=int(w[1].start + k[1]), pixels=int(q.sum()), unseen_jy_beam=round(float(e[w][k]), 2),
                              of_limit=round(float(score[w][k]), 2), coadd_jy_beam=round(float(np.nan_to_num(master)[w][k]), 2),
                              components_jy=round(float(np.abs(K[w][q]).sum()), 1), sum_jy=round(float(K[w][q].sum()), 1)))
    return take, found


def positive_clean(R, P, take):
    """Positive components (Jy per pixel) on the pixels of `take` that explain R there, down to STOP_NOISE times R's noise; the PSF at its full
    size between all pixels of the region."""
    pk = np.unravel_index(np.argmax(P), P.shape)
    y, x = np.nonzero(take)
    v, c, floor = R[y, x].copy(), np.zeros(y.size), STOP_NOISE * noise(R)
    for _ in range(MAX_COMPONENTS):
        k = int(np.argmax(v))
        if v[k] < floor:
            break
        c[k] += GAIN * v[k]
        v -= GAIN * v[k] * P[pk[0] + y - y[k], pk[1] + x - x[k]]
    out = np.zeros(R.shape)
    out[y, x] = c
    return out


def corrected(a, P, beam, master, h):
    """a = {model, final_residual, clean_residual, compact_restored} -> (the same without the false sources, new image - old, the regions)."""
    from exopipe.phase3.lib.hybrid.recon import conv_kernel
    n, P = a['model'].shape[0], np.nan_to_num(P) / np.nanmax(P)
    a, change, regions = {k: np.nan_to_num(v) for k, v in a.items()}, np.zeros((n, n)), []
    for _ in range(3):                            # a weaker row can show once a stronger one is gone
        take, found = regions_of(a['model'], a['final_residual'], P, beam, master, h)
        if not found:
            break
        L = np.where(take, a['model'], 0.0)
        D = positive_clean(a['final_residual'] + conv_kernel(L, P), P, take) - L
        BD, PD = conv_kernel(D, beam, n // 2, n // 2), conv_kernel(D, P)
        a = dict(model=a['model'] + D, final_residual=a['final_residual'] - PD, clean_residual=a['clean_residual'] - PD, compact_restored=a['compact_restored'] + BD)
        change += BD - PD
        regions += found
    return a, change, regions


def absent_peaks(new, master, h, n_rows=5):
    """The largest compact differences new - master (test TEST above); recorded, `verdict` fail when one is above the limit."""
    from astropy.wcs import WCS
    from scipy.ndimage import maximum_filter
    N, M = np.nan_to_num(new), np.nan_to_num(master)
    y, x = np.indices(N.shape)
    r = np.hypot(np.radians((x + 1 - h['CRPIX1']) * h['CDELT1']), np.radians((y + 1 - h['CRPIX2']) * h['CDELT2']))
    e = compact(N - M)
    e[(N == 0) | (M == 0) | (r > np.cos(np.radians(ELEVATION_DEG)))] = 0
    s, c, w, rows = noise(master), maximum_filter(np.abs(M), 7), WCS(h).celestial, []
    score = np.abs(e) / allowed(master, h, EXCESS)
    for _ in range(n_rows):
        j, i = np.unravel_index(np.argmax(score), score.shape)
        p = w.pixel_to_world(i, j)
        rows.append(dict(ra=round(p.ra.deg, 3), dec=round(p.dec.deg, 3), excess_jy_beam=round(float(e[j, i]), 2),
                         coadd_peak_jy_beam=round(float(c[j, i]), 2), of_limit=round(float(score[j, i]), 3)))
        score[max(j - SCALE, 0):j + SCALE + 1, max(i - SCALE, 0):i + SCALE + 1] = 0
    limits = dict(noise=EXCESS[0], coadd_within_3_pixels=EXCESS[1], coadd_within_4_beams=EXCESS[2], coadd_within_4_deg=EXCESS[3], elevation_deg=ELEVATION_DEG)
    return dict(noise_jy_beam=round(s, 4), limits=limits, rows=rows, max_of_limit=MAX_EXCESS, verdict='pass' if rows[0]['of_limit'] <= MAX_EXCESS else 'fail')


def test_absent_peaks(new, master, h, name):
    from exopipe.phase3.lib.hybrid.recon import ReconRefusal
    t = absent_peaks(new, master, h)
    if t['verdict'] != 'pass':
        raise ReconRefusal(f'{name}: compact peak that the co-add does not have, {t["rows"][0]}, noise {t["noise_jy_beam"]}, limits {t["limits"]} - REFUSING')
    return t


def load(src, v):
    """(record, {the four arrays}, image, PSF) of the installed reconstruction of one unit."""
    from exopipe.phase3.lib.hybrid import recon as REC
    from exopipe.phase3.lib.install.steps_common import md5
    with open(f'{src}/{v}_lsrecon.json') as f:
        base = json.load(f)
    for p, m in ((base['product']['path'], base['product']['md5']), (base['psf2x'], base['psf2x_md5'])):
        if md5(p) != m:
            raise REC.ReconRefusal(f'{p} changed since its record - REFUSING')
    return base, {k: rd(f'{src}/{v}_lsrecon_{k}.fits') for k in FILES}, rd(base['product']['path']), REC.splice_psf(rd(f'{src}/{v}_psf_stack.fits'), rd(base['psf2x']))


def base_of(src, v, master, h):
    """An installed reconstruction without its false sources: (record, arrays, image, regions)."""
    from exopipe.phase3.lib.hybrid import recon as REC
    base, a, image, P = load(src, v)
    a, change, regions = corrected(a, P, REC.beam_image(h, master.shape), master, h)
    return base, a, image + change, regions


def reconstruction(old, out, lst, band, v):
    """One unit without hourly images: the files of stage recon in out/<cell>; None when no region is found (nothing written)."""
    from exopipe.phase3.lib.hybrid import recon as REC
    REC.bind()
    src, wd = f'{old}/{lst}_{band}', f'{out}/{lst}_{band}'
    ind = inputs_dir(wd)
    mfile = f'{ind}/I_deep_NoTaper_{v}_{band}.fits'
    mh, master = fits.getheader(mfile), rd(mfile)
    base, a, new, regions = base_of(src, v, master, mh)
    if not regions:
        return None
    with open(f'{wd}/{v}_stack.json') as f:
        srec = json.load(f)
    rec = {k: x for k, x in base.items() if k not in ('product', 'product_pbcorr')}
    rec.update(pairs=regions, base_reconstruction=dict(path=base['product']['path'], md5=base['product']['md5'], generation=base['generation']),
               test_absent_peaks=test_absent_peaks(new, master, mh, f'{lst} {band} {v}'), test_compact_sources=REC.test_compact_sources(new, master, mh, lst, band))
    for k, what in FILES.items():
        fits.writeto(f'{wd}/{v}_lsrecon_{k}.fits', a[k].astype(np.float32), diag_header(mh, what), overwrite=True)
    rec['product'] = REC.write_master(new, mh, lst, band, v, wd, rec, srec['span'], srec.get('dirty_nights_dropped') or [])
    rec['product_pbcorr'] = REC.write_pbcorr_split(rec['product'], a['compact_restored'], band, v, ind, wd, srec['span'])
    REC._dump(rec, f'{wd}/{v}_lsrecon.json')
    return rec


def cell(old, out, name):
    """Both weightings of a cell; the files of an unchanged weighting are links to the old run's."""
    from exopipe.phase3.lib.hybrid import hour_scales as HS, recon as REC
    lst, band = name.split('_')
    src, here = os.path.realpath(f'{old}/{name}'), f'{out}/{name}'
    if os.path.lexists(here) or os.path.realpath(out) == os.path.realpath(old):
        raise REC.ReconRefusal(f'{here} exists, or the output run is the old run - REFUSING')
    os.makedirs(here)
    try:
        HS.link_stacks(src, here)
        said, changed = [], False
        for v in ('R075', 'R0'):
            t = reconstruction(old, out, lst, band, v)
            changed |= t is not None
            if t is None:
                for p in sorted(os.listdir(src)):
                    if p.startswith((f'{v}_lsrecon', f'I_deep_NoTaper_{v}_')):
                        os.symlink(os.path.realpath(f'{src}/{p}'), f'{here}/{p}')
                said.append(f'{v}: none')
            else:
                w = t['test_absent_peaks']['rows'][0]
                worst = max(t['pairs'], key=lambda g: abs(g['unseen_jy_beam']))['unseen_jy_beam']
                said.append(f'{v}: {len(t["pairs"])} regions, largest {worst} Jy/beam; left {w["excess_jy_beam"]} at a co-add peak of '
                            f'{w["coadd_peak_jy_beam"]}, {w["of_limit"]} of the limit')
        if not changed:                           # nothing to correct: the whole cell is the old run's
            shutil.rmtree(here)
            return HS.link(old, out, name) + '; no region'
    except BaseException:
        shutil.rmtree(here, ignore_errors=True)
        raise
    HS.carry_refusals(old, out, name)
    return f'{name} ' + ' | '.join(said)


def main(argv=None):
    a = sys.argv[1:] if argv is None else list(argv)
    if len(a) < 3:
        sys.exit(__doc__)
    from exopipe.phase3.lib.hybrid.recon import ReconRefusal
    bad = 0
    for name in a[2:]:
        try:
            print(cell(a[0], a[1], name), flush=True)
        except (ReconRefusal, RuntimeError, OSError, KeyError) as e:
            bad += 1
            print(f'{name} REFUSED: {type(e).__name__} {e}', flush=True)
    return 2 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
