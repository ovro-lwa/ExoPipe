"""New version of the deep co-adds: the installed ones times one number per LST hour and subband (Gregg 2026-12-29,
R-GREGG-20261229-FLUX-SCALE-AND-PRIMARY-BEAM-REDESIGN-APPROVED). No night is stacked again and no installed file is touched.

One LST hour, from the working cells <src>/<LST>_<scope>/coadd_final into a NEW root <dst>:
  subbands   I images x number; Stokes V: number x (V - L x I), L = the measured I to V leakage map of the subband, I = the
             Taper Robust 0 image of the same cell. It is taken out of the plain V image, before the V cleaning.
  widebands  Red, Green, Blue = weighted mean of the new subbands, Full = of the new Red, Green and Blue, with the pipeline's
             own stacking (phase2_science_agg._stack_images) and weights (pb_apply.subband_weights).
  then       the V cleaning (vclean_masters' engine) on the new V images, the beam maps and the beam-corrected images.
The number is in the pixels and in its own cards (HRSCALE, HRSCERR, HRSCVER); SHSCALE and FLUXCORR keep their values, and
flux_correction.pixel_factor multiplies all three. HRSCALE of a wideband is the weighted mean of its members' numbers.

A missing or repeated number, a mixed version, an input that already has the number, an output that exists: REFUSED.
usage: coadd_numbers.py <src> <dst> <LST> --numbers <csv> --leakage <csv> [--scopes 18MHz ... Full]
"""
import argparse
import csv
import os
import sys

import numpy as np
from astropy.io import fits

from exopipe.common import phase2_config as cfg

CARD, CARD_ERR, CARD_VER = 'HRSCALE', 'HRSCERR', 'HRSCVER'
I_IMAGES = ('I_deep_Taper_R0', 'I_deep_Taper_R075', 'I_deep_NoTaper_R0', 'I_deep_NoTaper_R075')
V_IMAGE, V_PARENT = 'V_deep_Taper_R0', 'I_deep_Taper_R0'
BANDS = ('Red', 'Green', 'Blue')


def read_numbers(path):
    """{(LST, subband): (number, error)}, version. Every row positive and finite, each cell once, one version."""
    out, versions = {}, set()
    with open(path) as fh:
        for r in csv.DictReader(fh):
            key, n, e = (r['lst'], r['band']), float(r['number']), float(r['number_err'])
            if key in out or not (np.isfinite(n) and n > 0 and np.isfinite(e)):
                raise RuntimeError(f'{path}: {key} repeated or not a positive number; REFUSING')
            out[key] = (n, e)
            versions.add(r['version'])
    if len(versions) != 1:
        raise RuntimeError(f'{path}: {len(versions)} versions; REFUSING')
    return out, versions.pop()


def read_leakage(path):
    """{subband: (degree, largest radius, coefficients)}, version."""
    out, versions = {}, set()
    with open(path) as fh:
        for r in csv.DictReader(fh):
            c = np.array([float(x) for x in r['coefficients'].split()])
            d = int(r['degree'])
            if len(c) != (d + 1) * (d + 2) // 2 or r['band'] in out:
                raise RuntimeError(f"{path}: {r['band']} has {len(c)} coefficients for degree {d}, or is repeated; REFUSING")
            out[r['band']] = (d, float(r['rmax']), c)
            versions.add(r['version'])
    if len(versions) != 1:
        raise RuntimeError(f'{path}: {len(versions)} versions; REFUSING')
    return out, versions.pop()


def leakage_map(hdr, shape, degree, rmax, coef):
    """L = sum c_ij l^i m^j on the grid of hdr (l east, m north: direction cosines from the field center). Farther out than
    rmax, where no source was measured, the value at rmax in the same direction."""
    y, x = np.mgrid[:shape[0], :shape[1]]
    ell = np.radians((x + 1 - hdr['CRPIX1']) * hdr['CDELT1'])
    m = np.radians((y + 1 - hdr['CRPIX2']) * hdr['CDELT2'])
    k = np.minimum(1.0, rmax / np.maximum(np.hypot(ell, m), 1e-9))
    ell, m = ell * k, m * k
    out, n = np.zeros(shape), 0
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            out += coef[n] * ell ** i * m ** j
            n += 1
    return out


def _read(path):
    with fits.open(path, memmap=False) as h:
        hdr, data = h[0].header.copy(), h[0].data
    if hdr.get(CARD) is not None:
        raise RuntimeError(f'{path} already has a number ({CARD} = {hdr[CARD]}); REFUSING')
    if not hdr.get('FLUXBAKE') or hdr.get('SHSCALE') is None:
        raise RuntimeError(f'{path}: not a flux-scaled co-add; REFUSING')
    return hdr, data


def _write(path, data, hdr, number, err, version, note):
    if os.path.exists(path):
        raise RuntimeError(f'{path} exists; REFUSING to overwrite')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdr[CARD] = (round(float(number), 6), 'number of this LST hour and band, in the pixels')
    hdr[CARD_ERR] = (round(float(err), 6), f'random error of {CARD}')
    hdr[CARD_VER] = (version[:60], f'table of {CARD}')
    hdr['HISTORY'] = note
    fits.writeto(path, data.astype(np.float32), hdr)


def new_subband(src, dst, lst, band, numbers, version, leakage, leak_version):
    """The five plain images of one subband cell; returns the files written."""
    cell = f'{lst}_{band}'
    n, e = numbers[(lst, band)]
    out = []
    for v in I_IMAGES + (V_IMAGE,):
        name = f'{cell}/coadd_final/{v}_{band}.fits'
        hdr, d = _read(f'{src}/{name}')
        note = f'{CARD}: installed co-add x {n:.4f}'
        if v == V_IMAGE:
            ih, i = _read(f'{src}/{cell}/coadd_final/{V_PARENT}_{band}.fits')
            if np.squeeze(i).shape != np.squeeze(d).shape:
                raise RuntimeError(f'{cell}: V and its Stokes I image differ in shape; REFUSING')
            d = d - (leakage_map(hdr, np.squeeze(d).shape, *leakage[band]) * np.squeeze(i)).reshape(d.shape)
            hdr['LEAKVER'] = (leak_version[:60], 'I to V leakage map taken out, V - L x I')
            note = f'{CARD}: {n:.4f} x (installed V co-add - L x {V_PARENT})'
        _write(f'{dst}/{name}', d * n, hdr, n, e, version, note)
        out.append(f'{dst}/{name}')
    return out


def new_wideband(src, dst, lst, scope, numbers, version, leak_version, work):
    """The five plain images of one wideband cell from the NEW images of its members."""
    from exopipe.phase2.phase2_science_agg import _stack_images
    from exopipe.phase3.lib.masters import pb_apply as PB
    cell, out = f'{lst}_{scope}', []
    for v in I_IMAGES + (V_IMAGE,):
        name = f'{cell}/coadd_final/{v}_{scope}.fits'
        hdr, old = _read(f'{src}/{name}')
        weights, _used, _missing = PB.subband_weights(lst, PB.constituent_dates(f'{src}/{name}'), category='deep')
        sub = {b: [s for s in cfg.SUBBAND_BANDS[b] if weights.get(s, 0.0) > 0] for b in BANDS}
        members = {b: sum(weights[s] for s in sub[b]) for b in BANDS} if scope == 'Full' else {s: weights[s] for s in sub[scope]}
        files = [f'{dst}/{lst}_{m}/coadd_final/{v}_{m}.fits' for m in members]
        lost = [f for f in files if not os.path.exists(f)]
        if lost or not members or min(members.values()) <= 0:
            raise RuntimeError(f'{cell} {v}: members missing or without weight ({[os.path.basename(f) for f in lost]}); REFUSING')
        os.makedirs(work, exist_ok=True)
        tmp = f'{work}/{cell}_{v}.fits'
        if not _stack_images(files, list(members.values()), tmp, f'{scope} from its corrected members'):
            raise RuntimeError(f'{cell} {v}: the stack was not made; REFUSING')
        with fits.open(tmp, memmap=False) as h:
            d = np.squeeze(h[0].data)
        os.remove(tmp)
        if d.shape != np.squeeze(old).shape:
            raise RuntimeError(f'{cell} {v}: shape {d.shape}, installed {np.squeeze(old).shape}; REFUSING')
        d = np.where(np.isfinite(np.squeeze(old)), d, np.nan)
        subs = [s for b in (BANDS if scope == 'Full' else (scope,)) for s in sub[b]]
        w = np.array([weights[s] for s in subs]) / sum(weights[s] for s in subs)
        ne = np.array([numbers[(lst, s)] for s in subs])
        if v == V_IMAGE:
            hdr['LEAKVER'] = (leak_version[:60], 'I to V leakage map taken out, V - L x I')
        _write(f'{dst}/{name}', d.reshape(old.shape), hdr, w @ ne[:, 0], np.sqrt(np.sum((w * ne[:, 1]) ** 2)), version,
               f'{CARD}: weighted mean of {len(files)} corrected members ' + ' '.join(members))
        out.append(f'{dst}/{name}')
    return out


def content_test(src, dst, lst, scope, numbers, leakage):
    """Reads both versions back. Subband: new = number x (old - L x I) in every pixel (relative 1e-5), same NaN pixels.
    Wideband: bright pixels new / old against the weighted mean of the numbers; returns {image: (median ratio, scatter)}."""
    res = {}
    for v in I_IMAGES + (V_IMAGE,):
        name = f'{lst}_{scope}/coadd_final/{v}_{scope}.fits'
        (h0, a), (h1, b) = ((fits.getheader(f'{r}/{name}'), np.squeeze(fits.getdata(f'{r}/{name}', memmap=False)).astype(np.float64))
                            for r in (src, dst))
        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
            raise RuntimeError(f'{dst}/{name}: NaN pixels differ from the installed image; REFUSING')
        if scope in cfg.ALL_SUBBANDS:
            want = a
            if v == V_IMAGE:
                i = np.squeeze(fits.getdata(f'{src}/{lst}_{scope}/coadd_final/{V_PARENT}_{scope}.fits', memmap=False))
                want = a - leakage_map(h0, a.shape, *leakage[scope]) * i
            want = want * numbers[(lst, scope)][0]
            ok = np.isfinite(b)
            worst = float(np.max(np.abs(b[ok] - want[ok])) / np.max(np.abs(want[ok])))
            if worst > 1e-6:
                raise RuntimeError(f'{dst}/{name}: pixels differ from number x installed by {worst:.1e} of the peak; REFUSING')
        s = 1.4826 * np.nanmedian(np.abs(a - np.nanmedian(a)))
        k = np.isfinite(a) & (np.abs(a) > 60 * s)
        q = b[k] / a[k] / float(h1[CARD])
        res[v] = (float(np.median(q)), float(1.4826 * np.median(np.abs(q - np.median(q)))), int(k.sum())) if k.sum() else None
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('src')
    p.add_argument('dst')
    p.add_argument('lst')
    p.add_argument('--numbers', required=True)
    p.add_argument('--leakage', required=True)
    p.add_argument('--work', required=True, help='node-local scratch folder')
    p.add_argument('--scopes', nargs='*', default=list(cfg.ALL_SUBBANDS) + list(BANDS) + ['Full'])
    a = p.parse_args(argv)
    if os.path.realpath(a.src) == os.path.realpath(a.dst) or os.path.realpath(a.dst).startswith(os.path.realpath(a.src) + '/'):
        raise RuntimeError('the new version needs a root of its own; REFUSING')
    numbers, version = read_numbers(a.numbers)
    leakage, leak_version = read_leakage(a.leakage)
    lost = [b for b in cfg.ALL_SUBBANDS if (a.lst, b) not in numbers or b not in leakage]
    if lost:
        raise RuntimeError(f'{a.lst}: no number or leakage map for {lost}; REFUSING')
    for s in a.scopes:
        if s in cfg.ALL_SUBBANDS:
            new_subband(a.src, a.dst, a.lst, s, numbers, version, leakage, leak_version)
        else:
            new_wideband(a.src, a.dst, a.lst, s, numbers, version, leak_version, a.work)
        r = content_test(a.src, a.dst, a.lst, s, numbers, leakage)
        print(f'{a.lst} {s}: written and read back; bright pixels new / installed / {CARD}: '
              + '; '.join(f'{v} ' + (f'{q[0]:.4f} (scatter {q[1]:.4f}, {q[2]} pixels)' if q else 'none') for v, q in r.items()), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
