"""Stokes I to V leakage of a night's own images (Phase 2, before the primary-beam correction and the hourly dewarp).

Every one-hour and 10-minute Stokes V image of the working folder becomes V - (L + c) x I, with I the Stokes I image of the same
time and weighting:
- L, the map of the table (l, m = direction cosines from the field center). A subband has one row for images made with the one old
  X-Y table (tables 'fixed') and one for images made with tables from a measured curve (header card XYCURVE; tables 'corrected':
  only what the calibration cannot take out, the beam's own leakage). So nothing is taken out twice. The second row also serves the
  subbands whose antenna leakage the calibration leaves in (LEAKCOR = F with a measured curve; 36, 41, 46 and 50 MHz since
  2026-12-31): that leakage is c + t (l^2 - m^2) / (2 - l^2 - m^2) over the sky; c is taken out as the night's constant, t stays in. Measured
  on LST 04h of 2026-12-29 and 2026-12-30, 1500 to 2600 sources a subband: |t| at 36 to 50 MHz at most 0.21 +- 0.09%, so at most 0.13% of
  I at 30 deg elevation, and less above. LIMIT: without the correction t is 0.4 to 0.5% at 55 MHz, 1.0 to 1.1% at 64, 2.4% at 73 and 3.9 to
  4.1% at 82 MHz, and 0.6 to 1.0% at 18 MHz: such a subband left uncorrected needs a row of its own.
- c, one constant of the subband: with NIGHT_CONSTANT the night's own, the robust mean of V/I - L over the bright sources of the
  night's one-hour image, else the table's. It comes mostly from the subtraction of the bright sources and changes from night to
  night: between those two nights by 0.1 to 0.2% of I, 0.3% at 32 MHz, 0.5 to 0.6% at 23 and 27 MHz. With fewer than MIN_SOURCES sources
  (noisy hours at 18 and 23 MHz) the table's is taken, and 0 when the row has none. The row 'corrected' has one in these two subbands, the
  mean of the two nights, for images whose leakage the calibration took out: 18 MHz -0.80 +- 0.10% of I (2026-12-29: -0.86; 2026-12-30:
  -0.68, -0.77 and -0.78 with three calibrations), 23 MHz -0.64 +- 0.30% (-0.92; -0.29, -0.36 and -0.41). Left in there (LEAKCOR = F,
  only with calibration records older than 2026-12-31) they are -1.6 and -1.5 to -2.1%. Card LEAKN tells how many sources there were.
Valid for the light of sources, not for the far sidelobes of a source whose V was not CLEANed.

What was taken out is on the images (cards LEAKVER, LEAKC, LEAKCERR, LEAKN) and in <subband>/V/<subband>-V-leakage.json, whose
coefficients include c: leakage_map(header, shape, degree, rmax, coefficients) x I is the whole correction, for stacks of the same
hour's 10-second frames, which Phase 2 does not make. The 10-second and 1-minute searches take out the hour's median: not needed."""
import csv
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits

from exopipe.common import xy_curve

TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'leakage', 'v_leakage_night_v6_20261231.csv')    # None: the step is off
NIGHT_CONSTANT = True                   # each night its own constant (Gregg 2026-12-30)
MIN_SOURCES = 30
MAX_ERROR = 0.02                        # a source counts when the noise of V is below this fraction of its Stokes I
MIN_ELEVATION_DEG = 30.0
ERROR_FLOOR = 0.002                     # scatter of V/I between sources that the noise does not explain
# bright sources that the peeling subtracts: Tau A, Vir A, Cyg A, Cas A (RA, Dec in degrees); what is left of them says nothing on V/I
SUBTRACTED = ((83.633, 22.014), (187.706, 12.391), (299.868, 40.734), (350.85, 58.815))
CARD = 'LEAKVER'
GRID = ('CRPIX1', 'CRPIX2', 'CDELT1', 'CDELT2')         # the map is computed once per subband


class LeakageRefused(RuntimeError):
    pass


def read_table(path):
    """{(subband, tables): dict(degree, rmax, coefficients, c or None, c_err)}, version. tables: 'fixed' or 'corrected'."""
    out, versions = {}, set()
    with open(path, newline='') as f:
        for r in csv.DictReader(f):
            key, coef = (r['band'], r['tables']), [float(x) for x in r['coefficients'].split()]
            d, rmax, c, e = int(r['degree']), float(r['rmax']), r['c'].strip(), r['c_err'].strip()
            row = dict(degree=d, rmax=rmax, coefficients=coef, c=float(c) if c else None, c_err=float(e) if e else None)
            if (key in out or key[1] not in ('fixed', 'corrected') or len(coef) != (d + 1) * (d + 2) // 2 or not 0 < rmax <= 1
                    or not np.all(np.isfinite(coef)) or not all(np.isfinite(x) for x in (row['c'], row['c_err']) if x is not None)):
                raise LeakageRefused(f'{path}: the row {key} is repeated or not usable')
            out[key] = row
            versions.add(r['version'])
    if len(versions) != 1 or not min(versions).strip() or 'draft' in min(versions).lower():
        raise LeakageRefused(f'{path}: versions {sorted(versions)}, not one final version')
    return out, versions.pop()


def images(sb_dir):
    """[(V image, its Stokes I image)] of a subband of the working folder, the one-hour image first."""
    out = []
    for cat in ('deep', '10min'):
        for v in sorted(glob.glob(os.path.join(sb_dir, 'V', cat, '*-image.fits'))):
            i = os.path.join(sb_dir, 'I', cat, os.path.basename(v).replace('-V-', '-I-', 1))
            if not os.path.exists(i):
                raise LeakageRefused(f'{os.path.basename(v)}: no Stokes I image {os.path.basename(i)}')
            out.append((v, i))
    if not out or f'{os.sep}deep{os.sep}' not in out[0][0]:
        raise LeakageRefused(f'{sb_dir}: no one-hour Stokes V image')
    return out


def _read(path):
    with fits.open(path, memmap=False) as h:
        return h[0].header.copy(), h[0].data


def tables_of(header):
    """The table's row for an image: 'fixed' for the one old X-Y table, 'corrected' for tables from a measured curve (XYCURVE), with or
    without the leakage taken out of the visibilities (LEAKCOR)."""
    v, curve = header.get('LEAKCOR', False), xy_curve.of(header)
    if not isinstance(v, bool):
        raise LeakageRefused(f'card LEAKCOR = {v!r}, not T or F')
    return 'corrected' if v or curve != xy_curve.FIXED else 'fixed'


def sources(v, i, header):
    """(V/I, its error, y, x) at the bright isolated maxima of i above MIN_ELEVATION_DEG, the subtracted sources left out."""
    from astropy.wcs import WCS
    from scipy.ndimage import maximum_filter
    n, scale = len(i), abs(header['CDELT2'])
    beam = max(1, int(round(header['BMAJ'] / scale)))
    y, x = np.ogrid[:n, :n]
    near = np.hypot(x + 1 - header['CRPIX1'], y + 1 - header['CRPIX2']) * np.radians(scale) < np.cos(np.radians(MIN_ELEVATION_DEG))
    top = np.where(np.isfinite(i), i, -np.inf)
    noise = 1.4826 * np.nanmedian(np.abs(v[near] - np.nanmedian(v[near])))
    peaks = near & (top == maximum_filter(top, size=6 * beam + 1)) & (top > noise / MAX_ERROR / 2)
    ys, xs = np.nonzero(peaks)
    ra, dec = WCS(header).celestial.all_pix2world(xs, ys, 0)
    keep = np.isfinite(ra)
    for a, d in SUBTRACTED:
        keep &= np.hypot((((ra - a) + 180) % 360 - 180) * np.cos(np.radians(d)), dec - d) > 0.5
    r, e = np.empty(len(ys)), np.empty(len(ys))
    for k, (b, a) in enumerate(zip(ys, xs)):
        around = v[max(0, b - 5 * beam):b + 5 * beam + 1, max(0, a - 5 * beam):a + 5 * beam + 1]
        r[k], e[k] = v[b, a] / i[b, a], 1.4826 * np.nanmedian(np.abs(around - np.nanmedian(around))) / i[b, a]
    keep &= np.isfinite(r) & np.isfinite(e) & (e > 0) & (e < MAX_ERROR)
    return r[keep], np.hypot(e[keep], ERROR_FLOOR), ys[keep], xs[keep]


def robust_mean(r, e):
    """(mean, its error) weighted by the errors; sources far off (true circular polarization, leftovers) get no weight."""
    w = 1 / e ** 2
    c = np.average(r, weights=w)
    for _ in range(12):
        z = (r - c) / e
        s = max(1.0, 1.4826 * np.median(np.abs(z - np.median(z))))
        q = w * np.clip(1 - (z / (5 * s)) ** 2, 0, 1) ** 2
        c = np.sum(q * r) / np.sum(q)
    return float(c), float(s / np.sqrt(np.sum(q)))


def correct_subband(sb_dir, subband, table, version, night_constant):
    """Corrects the subband's images in place and writes the record; returns the record."""
    from exopipe.phase3.lib.masters.coadd_numbers import leakage_map
    todo = images(sb_dir)
    head = [_read(p)[0] for pair in todo for p in pair]
    record_path = os.path.join(sb_dir, 'V', f'{subband}-V-leakage.json')
    done = {h.get(CARD) for h in head[::2]}
    if done != {None}:
        if done == {version[:60]} and os.path.exists(record_path):      # an earlier run of the same working folder
            with open(record_path) as f:
                return json.load(f)
        raise LeakageRefused(f'{subband}: images corrected before with {sorted(map(str, done))}, now {version}')
    state = {(tables_of(h), xy_curve.of(h), h.get('LEAKCOR', False)) for h in head}
    if len(state) != 1:
        raise LeakageRefused(f'{subband}: images of different calibration tables {sorted(state)}')
    tables, curve, leakcor = state.pop()
    row = table.get((subband, tables))
    if row is None:
        raise LeakageRefused(f'{subband}: the table has no row for images with tables {tables!r}')
    c, err, n = row['c'], row['c_err'], 0
    origin = 'table'
    for k, (vp, ip) in enumerate(todo):
        (vh, vd), (ih, idata) = _read(vp), _read(ip)
        v, i = np.squeeze(vd).astype(np.float64), np.squeeze(idata).astype(np.float64)
        if v.shape != i.shape or any(abs(vh[q] - ih[q]) > 1e-9 for q in GRID + ('CRVAL1', 'CRVAL2')):
            raise LeakageRefused(f'{os.path.basename(vp)}: not on the grid of its Stokes I image')
        grid = v.shape + tuple(vh[q] for q in GRID)
        if k == 0:
            ell, first = leakage_map(vh, v.shape, row['degree'], row['rmax'], row['coefficients']), grid
            if night_constant:
                r, e, ys, xs = sources(v, i, vh)
                n = len(r)
                if n >= MIN_SOURCES:
                    (c, err), origin = robust_mean(r - ell[ys, xs], e), 'night'
            if c is None:
                c, origin = 0.0, 'night: too few sources'
        if grid != first:
            raise LeakageRefused(f'{os.path.basename(vp)}: not on the grid of the one-hour image')
        vh[CARD] = (version[:60], 'I to V leakage taken out, V - (L + c) x I')
        vh['LEAKC'] = (round(c, 7), f'constant c, from the {origin}')
        if err is not None:
            vh['LEAKCERR'] = (round(err, 7), 'error of LEAKC')
        vh['LEAKN'] = (n, 'sources of the one-hour image behind LEAKC')
        vh['HISTORY'] = f'I to V leakage (table {version}, rows {tables}) taken out with {os.path.basename(ip)}'
        tmp = vp + '.tmp'
        fits.writeto(tmp, (v - (ell + c) * i).astype(vd.dtype.newbyteorder('=')).reshape(vd.shape), vh, overwrite=True)
        os.replace(tmp, vp)
    rec = dict(subband=subband, version=version, tables=tables, xycurve=curve, leakcor=leakcor, degree=row['degree'], rmax=row['rmax'],
               coefficients=[row['coefficients'][0] + c] + list(row['coefficients'][1:]), c=c, c_err=err, c_from=origin, n_sources=n,
               images=[os.path.basename(p) for p, _ in todo])
    with open(record_path + '.tmp', 'w') as f:
        json.dump(rec, f, indent=1)
    os.replace(record_path + '.tmp', record_path)
    return rec


def correct_hour(work_dir, subbands, logger, max_workers=8):
    """The step. Returns {subband: record}; {} when it is off. Refuses the hour when a subband cannot be corrected: V images with and
    without leakage must not go into one search."""
    if not TABLE:
        return {}
    table, version = read_table(TABLE)
    out, failed = {}, []
    with ProcessPoolExecutor(max_workers=max(1, min(max_workers, len(subbands)))) as pool:
        jobs = {sb: pool.submit(correct_subband, os.path.join(work_dir, sb), sb, table, version, NIGHT_CONSTANT) for sb in subbands}
        for sb, job in jobs.items():
            try:
                out[sb] = r = job.result()
                logger.info(f"  {sb}: I to V leakage taken out of {len(r['images'])} images, constant {100 * r['c']:+.3f}% of I "
                            f"({r['c_from']}, {r['n_sources']} sources)")
            except Exception as e:
                failed.append(f'{sb}: {type(e).__name__}: {e}')
    if failed:
        raise LeakageRefused(f'{len(failed)} of {len(subbands)} subbands not corrected: ' + '; '.join(failed[:3]))
    return out
