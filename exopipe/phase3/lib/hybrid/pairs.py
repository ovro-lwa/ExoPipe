"""False compact sources of a reconstruction: rows of components of opposite sign that the data do not contain.

WHY. recon.idclean's image is model (x) restoring beam + (dirty image - model (x) PSF). The restoring beam is a Gaussian and responds to
structure finer than the longest baseline; the PSF does not. Components of opposite sign one or two pixels apart can therefore grow without
limit: the residual stays small and the image gets a row of false sources. Survey of 2026-12-31 (720 subband reconstructions, 24 LST hours):
72 of the 432 Robust -0.75 images incl. widebands differ from the co-add by more than 100 Jy/beam at a place where most co-adds have nothing, at worst
2279 Jy/beam (LST 18h 59 MHz). The filled hybrids and the mosaics take only scales below hybrid.HYB_U_OUT wavelengths from a reconstruction
and hold no such source.

WHAT. A region is every connected set of opposite neighbors (min(highest, -lowest) component within BOX pixels above PAIR_JY), grown by GROW
pixels. It is made again where the image has compact structure (scales below SCALE pixels) that the co-add does not have AND that comes from what
the PSF does not see: image - co-add and model (x) (beam - PSF) of the same sign, both above the largest of UNSEEN = (times the co-add's noise,
times the co-add's largest value within 3 pixels, within NEAR_BEAMS beam widths). Its components are taken out of the model, their response
model (x) PSF goes back to the residual, and the region is CLEANed again there with POSITIVE components only, which cannot form such a row (a row
can run through a real source: Virgo A at LST 07h 18 MHz). Model (x) PSF + residual is unchanged: nothing that the data hold is lost, and a
region made again without need only has its sources CLEANed a second time.
Scales below hybrid.HYB_U_OUT wavelengths (a cosine to 0 at twice that) stay the old reconstruction's in model and residual: the rows have next to
nothing there, and positive components alone would leave a broad excess where a partly subtracted source also has negative remains (Cygnus A at
LST 23h 50 MHz: 101 Jy within 0.25 deg, co-add 65, old reconstruction 64). A filled hybrid therefore does not change through this step.

TEST (absent_peaks). The largest compact difference reconstruction - co-add, both signs, above ELEVATION_DEG, in units of the largest of EXCESS:
times the noise, times the co-add within 3 pixels, within NEAR_BEAMS beam widths, within FAR_DEG. Refused above MAX_EXCESS of these units, fixed once
from all 720 corrected reconstructions (2026-12-31): the largest is 1.19, 6 are above 1.0, and the distribution has no gap. In the archived
reconstructions of the same 720 cells 78 are above 1.5, up to 228. The largest difference in each of the 58 units above 0.7 belongs to the remains and
sidelobes of Cassiopeia A, Cygnus A, Hercules A or (23h 64 MHz) Taurus A, or is a false row of the co-add itself (11h 69 MHz, 04h 73 MHz); the part
of it that the data do not hold is at most 0.40 of a unit.

TEST (source_fluxes). At every strong source and every region CLEANed again: the flux within FLUX_BOX_DEG, less the sky around, must be near that of
the co-add or of the old reconstruction; the smaller difference in units of the largest of FLUX_SCALE. Refused above MAX_FLUX. The scales were set
2026-12-31 on two runs of 673 units: 134 units of a version of this step that left a broad excess at partly subtracted sources are above 1 (Cygnus A
at LST 23h 50 MHz 1.15), and 2 of the corrected version, both at LST 08h 64 MHz, where the hourly image holds other remains of Cassiopeia A than
the co-add (hour_scales keeps the places of the strong sources since then). The next largest is 0.96.

usage: python3 -m exopipe.phase3.lib.hybrid.pairs <old run> <output run> <LST>_<band> [...]
    cells that no hourly image reaches (hour_scales does the same to its base): the stacks as links, the reconstruction corrected; a cell in
    which no region is found is linked as it is
       python3 -m exopipe.phase3.lib.hybrid.pairs --judge <run> <LST>_<band> [...]
    the measurements in the records (these tests, and hour_scales' blobs) under this code's limits, and the strong sources of the filled hybrids; the
    hybrid step refuses a record without it. A reconstruction that the run took over from an older one is measured here, once
    `rescale.py hybrids` has made its record a file of the run with the mark `taken_over`. Refused: a file that is not the record's (its folder,
    its md5), a record that is a link or has no tests and no mark, and a cell in which there is nothing to judge
"""
import json
import os
import shutil
import sys

import numpy as np
from astropy.io import fits

from exopipe.phase3.lib.hybrid.common import HOUR_GEN, diag_header, inputs_dir, lowpass, rd
from exopipe.phase3.lib.search import size_rule

BOX, PAIR_JY, GROW, SCALE, ELEVATION_DEG = 7, 2.0, 4, 25, 10.5
NEAR_BEAMS, FAR_DEG = 4.0, 4.0
UNSEEN, EXCESS = (5.0, 0.5, 0.03, 0.0), (60.0, 1.0, 0.15, 0.05)       # x noise, x co-add within 3 pixels, within NEAR_BEAMS, within FAR_DEG
MAX_EXCESS = 1.5
FLUX_BOX_DEG, FLUX_RING_DEG, MAX_FLUX = 0.25, (0.5, 0.8), 1.0
FLUX_SCALE = {'strong source': (10.0, 0.3), 'region': (15.0, 0.45)}           # x noise of the box, x the co-add's largest value in it
STRONG = size_rule.ATEAM + ((69.268, 29.671),)              # Cas A, Cyg A, Tau A, Vir A, Her A, Hydra A and 3C 123
GAIN, STOP_NOISE, MAX_COMPONENTS = 0.1, 3.0, 50000
FILES = {'model': 'sky model without components that the PSF does not see, Jy/pixel', 'final_residual': 'dirty stack - model (x) PSF, Jy/beam',
         'clean_residual': 'image-domain CLEAN residual, Jy/beam', 'compact_restored': 'restored point (scale-0) CLEAN components, Jy/beam'}


def peak_limits():
    return dict(noise=EXCESS[0], coadd_within_3_pixels=EXCESS[1], coadd_within_4_beams=EXCESS[2], coadd_within_4_deg=EXCESS[3], elevation_deg=ELEVATION_DEG)


def flux_limits():
    return dict(noise_of_the_box_and_coadd_peak_in_it={k: list(v) for k, v in FLUX_SCALE.items()}, box_deg=FLUX_BOX_DEG, elevation_deg=ELEVATION_DEG)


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
    """a = {model, final_residual, clean_residual, compact_restored} -> (the same without the false sources, new image - old, the regions).
    compact_restored gets the new point components as they are."""
    from exopipe.phase3.lib.hybrid.recon import conv_kernel
    n, P = a['model'].shape[0], np.nan_to_num(P) / np.nanmax(P)
    a, change, regions, cd = {k: np.nan_to_num(v) for k, v in a.items()}, np.zeros((n, n)), [], abs(float(h['CDELT1']))
    for _ in range(3):                            # a weaker row can show once a stronger one is gone
        take, found = regions_of(a['model'], a['final_residual'], P, beam, master, h)
        if not found:
            break
        L = np.where(take, a['model'], 0.0)
        D = positive_clean(a['final_residual'] + conv_kernel(L, P), P, take) - L
        points, D = conv_kernel(D, beam, n // 2, n // 2), D - lowpass(D, cd, scale=2.0)
        PD = conv_kernel(D, P)
        a = dict(model=a['model'] + D, final_residual=a['final_residual'] - PD, clean_residual=a['clean_residual'] - PD, compact_restored=a['compact_restored'] + points)
        change += conv_kernel(D, beam, n // 2, n // 2) - PD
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
    return dict(noise_jy_beam=round(s, 4), limits=peak_limits(), rows=rows, max_of_limit=MAX_EXCESS, verdict='pass' if rows[0]['of_limit'] <= MAX_EXCESS else 'fail')


def test_absent_peaks(new, master, h, name):
    return judged_peaks(absent_peaks(new, master, h), name)


def judged_peaks(t, name):
    """A measurement of absent_peaks under this code's MAX_EXCESS."""
    from exopipe.phase3.lib.hybrid.recon import ReconRefusal
    if t['limits'] != peak_limits():
        raise ReconRefusal(f'{name}: absent peaks measured in units {t["limits"]}, this code\'s are {peak_limits()} - REFUSING')
    if not t['rows'][0]['of_limit'] <= MAX_EXCESS:
        raise ReconRefusal(f'{name}: compact peak that the co-add does not have, {t["rows"][0]}, noise {t["noise_jy_beam"]}, limits {t["limits"]} - REFUSING')
    return dict(t, max_of_limit=MAX_EXCESS, verdict='pass')


def box_flux(a, y, x, cd, area):
    """Flux within FLUX_BOX_DEG (a square) of a pixel less the median of the ring FLUX_RING_DEG around it, Jy; area = the beam's, pixels.
    None at the edge of the image."""
    n = int(np.ceil(FLUX_RING_DEG[1] / cd))
    q, g = a[max(y - n, 0):y + n + 1, max(x - n, 0):x + n + 1], np.indices((2 * n + 1, 2 * n + 1)) - n
    if q.shape != g.shape[1:]:
        return None
    r, b = np.hypot(*g) * cd, np.abs(g).max(0) * cd <= FLUX_BOX_DEG
    return float(q[b].sum() - np.median(q[(r > FLUX_RING_DEG[0]) & (r < FLUX_RING_DEG[1])]) * b.sum()) / area


def source_fluxes(new, old, master, h, regions, n_rows=10):
    """The flux at every strong source (STRONG, at the co-add's peak within 0.4 deg) and every region made again, above ELEVATION_DEG, in the co-add,
    the old and the new reconstruction. off = the smaller of |new - old| and |new - co-add|, in units of the largest of FLUX_SCALE. `old` is the older run's
    reconstruction; for a new one (recon.recon_variant) the same image before the false sources were taken out, and for one taken over the co-add."""
    from astropy.coordinates import SkyCoord
    from astropy.wcs import WCS
    N, O, M = (np.nan_to_num(a).astype(float) for a in (new, old, master))
    cd, w, s, rows = abs(float(h['CDELT1'])), WCS(h).celestial, noise(master), []
    area = np.pi / 4 / np.log(2) * h['BMAJ'] * h['BMIN'] / cd ** 2
    k, m = int(0.4 / cd), int(FLUX_BOX_DEG / cd)
    at = [('region', g['y'], g['x']) for g in regions]
    for ra, dec in STRONG:
        x, y = w.world_to_pixel(SkyCoord(ra, dec, unit='deg'))
        if np.isfinite(x) and min(x, y) > k and max(x, y) < N.shape[0] - k - 1:
            y, x = int(y) - k, int(x) - k
            j, i = np.unravel_index(np.argmax(M[y:y + 2 * k + 1, x:x + 2 * k + 1]), (2 * k + 1, 2 * k + 1))
            at.append(('strong source', y + int(j), x + int(i)))
    for what, y, x in at:
        f = [box_flux(a, y, x, cd, area) for a in (M, O, N)]
        far = np.hypot(np.radians((x + 1 - h['CRPIX1']) * h['CDELT1']), np.radians((y + 1 - h['CRPIX2']) * h['CDELT2']))
        if None in f or far > np.cos(np.radians(ELEVATION_DEG)) or not M[y, x]:
            continue
        peak = float(np.abs(M[y - m:y + m + 1, x - m:x + m + 1]).max())
        box, c = s * np.sqrt((2 * m + 1) ** 2 / area), w.pixel_to_world(x, y)
        scale = max(FLUX_SCALE[what][0] * box, FLUX_SCALE[what][1] * peak)
        rows.append(dict(at=what, ra=round(c.ra.deg, 3), dec=round(c.dec.deg, 3), coadd_jy=round(f[0], 2), old_jy=round(f[1], 2), new_jy=round(f[2], 2),
                         coadd_peak_jy_beam=round(peak, 2), noise_of_the_box_jy=round(box, 2), of_limit=round(min(abs(f[2] - f[1]), abs(f[2] - f[0])) / scale, 3)))
    rows.sort(key=lambda q: -q['of_limit'])
    return dict(n=len(rows), rows=rows[:n_rows], limits=flux_limits())


def fluxes_measured(t, name):
    from exopipe.phase3.lib.hybrid.recon import ReconRefusal
    if t['limits'] != flux_limits() or not t['rows']:                      # Cassiopeia A or Cygnus A is above ELEVATION_DEG at every LST
        raise ReconRefusal(f'{name}: fluxes measured at {len(t["rows"])} places in units {t["limits"]}, this code\'s are {flux_limits()} - REFUSING')


def judged_flux(t, name):
    """A measurement of source_fluxes under this code's MAX_FLUX."""
    from exopipe.phase3.lib.hybrid.recon import ReconRefusal
    fluxes_measured(t, name)
    if not t['rows'][0]['of_limit'] <= MAX_FLUX:
        raise ReconRefusal(f'{name}: flux of neither the co-add nor the old reconstruction, {t["rows"][0]}, limits {t["limits"]} - REFUSING')
    return dict(t, max_of_limit=MAX_FLUX, verdict='pass')


def judged_filled(filled, master, h, name, generation):
    """The strong sources in a filled hybrid (above ELEVATION_DEG): it keeps the co-add's flux, within the same limit. One whose large scales come from
    hourly images (generation = its LSRGEN) is refused when it does not. Any other is the standing hybrid, whose large scales no hourly image touched: its
    difference to the co-add is recorded, above the limit as a caveat."""
    from exopipe.phase3.lib.hybrid.recon import ReconRefusal
    t = source_fluxes(filled, master, master, h, [], n_rows=len(STRONG))
    fluxes_measured(t, name)
    ok = t['rows'][0]['of_limit'] <= MAX_FLUX
    if not ok and HOUR_GEN in generation:
        raise ReconRefusal(f'{name}: the filled hybrid does not keep the co-add\'s flux, {t["rows"][0]}, limits {t["limits"]} - REFUSING')
    for q in t['rows']:
        del q['old_jy']                           # the co-add stands in its place
    return dict(t, generation=generation, max_of_limit=MAX_FLUX, verdict='pass' if ok else 'caveat')


def filled_unjudged(rec):
    """A hybrid record without a verdict of judged_filled under this code's limit; a caveat is one for hybrids without hourly large scales only."""
    t = rec.get('test_strong_sources') or {}
    return (t.get('verdict') not in (('pass',) if HOUR_GEN in t.get('generation', HOUR_GEN) else ('pass', 'caveat'))
            or t.get('max_of_limit') != MAX_FLUX or t.get('limits') != flux_limits())


def unjudged(rec):
    """A record of a reconstruction without a pass of the tests of this module (and of hour_scales) under this code's limits and units; so is
    one from before these tests, unless it was taken over with the mark of rescale.taken_over and judged here."""
    from exopipe.phase3.lib.hybrid import hour_scales as HS
    want = [('test_absent_peaks', dict(max_of_limit=MAX_EXCESS, limits=peak_limits())), ('test_source_flux', dict(max_of_limit=MAX_FLUX, limits=flux_limits()))]
    want += [('test_blobs', dict(limit=HS.MAX_BLOB))] if 'hours' in rec else []
    return not tested(rec) or any((rec.get(k) or {}).get(q) != x for k, w in want for q, x in dict(w, verdict='pass').items())


def tested(rec):
    return any(k in rec for k in ('pairs', 'hours', 'taken_over'))


def elsewhere(path, record):
    """A product that does not lie beside the record that names it."""
    return os.path.dirname(os.path.realpath(path)) != os.path.dirname(os.path.realpath(record))


def of_record(product, record):
    """The image a record names: the one beside it, unchanged since."""
    from exopipe.phase3.lib.hybrid.recon import ReconRefusal
    from exopipe.phase3.lib.install.steps_common import md5
    if elsewhere(product['path'], record) or md5(product['path']) != product['md5']:
        raise ReconRefusal(f'{record} names {product["path"]}, which is not beside it or has another md5 - REFUSING')
    return rd(product['path'])


def judge(run, name):
    """The recorded measurements of a finished cell under this code's limits (the limits are set from the measurements of all cells, so the run
    comes first), and the strong sources of its filled hybrids, measured here; the record gets limit and verdict, a refusal leaves it as it was.
    The reconstruction of a wideband or Full is the sum of judged ones and has no tests of its own. Returns what was judged."""
    from exopipe.phase3.lib.hybrid import hour_scales as HS, recon as REC
    from exopipe.phase3.lib.install.steps_common import md5
    said, d, scope = [], f'{run}/{name}', name.split('_')[-1]
    if not os.path.isdir(d) or os.path.islink(d):
        raise REC.ReconRefusal(f'{d}: no folder of this run - REFUSING')
    most = lambda t: max([q['of_limit'] for q in t['rows']])

    def record(p):
        if os.path.islink(p):
            raise REC.ReconRefusal(f'{p} is an older run\'s: make it a file of this one first (rescale.py hybrids) - REFUSING')
        with open(p) as f:
            return json.load(f)

    for v in ('R075', 'R0') if scope.endswith('MHz') else ():
        p, what = f'{d}/{v}_lsrecon.json', f'{name} {v}'
        rec = record(p)
        if not tested(rec):
            raise REC.ReconRefusal(f'{p}: no tests for false sources, and no mark that it was taken over (rescale.py hybrids) - REFUSING')
        new, f = of_record(rec['product'], p), f'{inputs_dir(d)}/I_deep_NoTaper_{v}_{scope}.fits'
        old = lambda t, now: (t or {}).get('limits') != now                    # not measured, or in other units
        if old(rec.get('test_absent_peaks'), peak_limits()):
            rec['test_absent_peaks'] = absent_peaks(new, rd(f), fits.getheader(f))
        if old(rec.get('test_source_flux'), flux_limits()):
            if 'base_reconstruction' in rec:
                b = rec['base_reconstruction']
                if md5(b['path']) != b['md5']:
                    raise REC.ReconRefusal(f'{b["path"]} changed since {p} - REFUSING')
            elif 'taken_over' not in rec:
                raise REC.ReconRefusal(f'{p}: its image before the correction is gone; make the reconstruction again (stage recon) - REFUSING')
            rec['test_source_flux'] = source_fluxes(new, rd(rec['base_reconstruction']['path'] if 'base_reconstruction' in rec else f), rd(f), fits.getheader(f), rec.get('pairs', []))
        rec['test_absent_peaks'] = judged_peaks(rec['test_absent_peaks'], what)
        rec['test_source_flux'] = judged_flux(rec['test_source_flux'], what)
        if 'hours' in rec:
            rec['test_blobs'] = HS.judged_blobs(rec['test_blobs'], what)
        REC._dump(rec, p)
        said.append(f'{v}{" (taken over)" if "taken_over" in rec else ""}: absent peak {most(rec["test_absent_peaks"])}, flux {most(rec["test_source_flux"])}'
                    + (f', blob {rec["test_blobs"]["rows"][0]["blob_jy_taper_beam"]}' if 'hours' in rec else ''))
    for v in ('R075', 'R0'):
        p = f'{d}/{v}_hybrid.json'
        if not os.path.lexists(p):
            continue
        rec = record(p)
        rec['test_strong_sources'] = judged_filled(of_record(rec['product'], p), rd(rec['taper_master']), fits.getheader(rec['taper_master']), f'{name} {v}',
                                                   fits.getheader(rec['product']['path'])['LSRGEN'])
        REC._dump(rec, p)
        said.append(f'{v} filled hybrid: strong sources {most(rec["test_strong_sources"])} {rec["test_strong_sources"]["verdict"]}')
    if not said:
        raise REC.ReconRefusal(f'{d}: nothing to judge - REFUSING')
    return f'{name} pass ' + ' | '.join(said)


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
    """One unit without hourly images: the files of stage recon in out/<cell>; only tested, nothing written, when no region is found."""
    from exopipe.phase3.lib.hybrid import recon as REC
    REC.bind()
    src, wd = f'{old}/{lst}_{band}', f'{out}/{lst}_{band}'
    ind = inputs_dir(wd)
    mfile = f'{ind}/I_deep_NoTaper_{v}_{band}.fits'
    mh, master = fits.getheader(mfile), rd(mfile)
    base, a, new, regions = base_of(src, v, master, mh)
    tested = test_absent_peaks(new, master, mh, f'{lst} {band} {v}')
    if not regions:
        return dict(pairs=[], test_absent_peaks=tested)
    with open(f'{wd}/{v}_stack.json') as f:
        srec = json.load(f)
    rec = {k: x for k, x in base.items() if k not in ('product', 'product_pbcorr')}
    rec.update(pairs=regions, base_reconstruction=dict(path=base['product']['path'], md5=base['product']['md5'], generation=base['generation']),
               test_absent_peaks=tested, test_source_flux=judged_flux(source_fluxes(new, rd(base['product']['path']), master, mh, regions), f'{lst} {band} {v}'),
               test_compact_sources=REC.test_compact_sources(new, master, mh, lst, band))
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
            w = t['test_absent_peaks']['rows'][0]
            left = f'left {w["excess_jy_beam"]} at a co-add peak of {w["coadd_peak_jy_beam"]}, {w["of_limit"]} of the limit'
            changed |= bool(t['pairs'])
            if not t['pairs']:
                for p in sorted(os.listdir(src)):
                    if p.startswith((f'{v}_lsrecon', f'I_deep_NoTaper_{v}_')):
                        os.symlink(os.path.realpath(f'{src}/{p}'), f'{here}/{p}')
                said.append(f'{v}: no region; {left}')
            else:
                worst = max(t['pairs'], key=lambda g: abs(g['unseen_jy_beam']))['unseen_jy_beam']
                said.append(f'{v}: {len(t["pairs"])} regions, largest {worst} Jy/beam; {left}')
        if not changed:                           # nothing to correct: the whole cell is the old run's
            shutil.rmtree(here)
            return HS.link(old, out, name) + '; ' + ' | '.join(said)
    except BaseException:
        shutil.rmtree(here, ignore_errors=True)
        raise
    HS.carry_refusals(old, out, name)
    return f'{name} ' + ' | '.join(said)


def main(argv=None):
    a = sys.argv[1:] if argv is None else list(argv)
    if len(a) < 3:
        sys.exit(__doc__)
    judging = a[0] == '--judge'                   # --judge <run> <cell> ... : the recorded measurements under this code's limits
    bad = 0
    for name in a[2:]:
        try:
            print(judge(a[1], name) if judging else cell(a[0], a[1], name), flush=True)
        except Exception as e:                    # any fault of one cell: the others are still done
            bad += 1
            print(f'{name} REFUSED: {type(e).__name__} {e}', flush=True)
    return 2 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
