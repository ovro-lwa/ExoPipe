"""New version of the deep co-adds: the installed ones times one number per LST hour and subband (Gregg 2026-12-29,
R-GREGG-20261229-FLUX-SCALE-AND-PRIMARY-BEAM-REDESIGN-APPROVED). No night is stacked again and no installed file is touched.

One LST hour, from the working cells <src>/<LST>_<scope>/coadd_final into a NEW root <dst>:
  subbands   I images x number; Stokes V: number x (V - L x I), L = the measured I to V leakage map of the subband, I = the
             Taper Robust 0 image of the same cell. It is taken out of the plain V image, before the V cleaning, and only in
             the subbands the leakage table lists (Gregg 2026-12-29: "subtract the leakage near 33 MHz"); the others: x number.
  widebands  Red, Green, Blue = weighted mean of the new subbands, Full = of the new Red, Green and Blue, with the pipeline's
             own stacking (phase2_science_agg._stack_images) and weights (pb_apply.subband_weights).
  then       the V cleaning (vclean_masters' engine) on the new V images, the beam maps and the beam-corrected images.
The number is in the pixels and in its own cards (HRSCALE, HRSCERR, HRSCVER); SHSCALE and FLUXCORR keep their values, and
flux_correction.pixel_factor multiplies all three. HRSCALE of a wideband is measured: the median of new / installed over its
bright pixels (Taper Robust -0.75). It holds the hour numbers AND the difference between the installed wideband and the sum of
its own installed subbands (LST 09h, measured by the refactor chat with every number 1: Red 1.052, Green 1.003, Blue 0.990, Full
0.975), which the new wideband does not have; the weighted mean of its members' numbers is in HISTORY, HRSCALE over it is that step.
FLUXVER is new (FLUX_VERSION): code that does not know HRSCALE refuses the files (membership.REQUIRED_FLUXVER). THERMNOI of
a Stokes I image is the installed value x HRSCALE, that of the V image follows the noise of the new V image; IMGRMS follows the
noise of the image itself. CONSTDIG stays: it is the md5 of the nights, not of pixels. These noise cards are provisional: after the
V cleaning and the beam-corrected images, coadd_cards.py sets THERMNOI, IMGRMS, the names and the md5 cards of all 12 images by the
definitions of the installed co-adds. A cell is finished only after it.

A wideband that had a master dewarp of its own loses it (its MDW cards go): its members carry theirs. In 16 of the 17 such cells
its sources are then as close to VLSSr as in the installed co-add (at most 0.02 arcmin worse); 09h Red: 1.22 instead of 0.90
arcmin. Run the master dewarp step (lib/dewarp/master_dewarp.py) on the new cells after their beam maps: its gates decide.

weights.csv (nights and weights: the same) is copied. Not copied: admissions.csv (md5 of the old pixels), the leave-one-out co-adds
and the residuals of the installed cell.

STOKES I ALONE (--stokes I): the four I images, in <dst>/<cell>/coadd_stokes_i, which no reader takes for a finished cell.
--stokes V adds the V image to such a cell, made with the same number table, leaves the I files as they are and then renames the
folder to coadd_final. Both ways give the same I files as --stokes IV (the default: all five). A cell that got a master dewarp
in between by coadd_dewarp.py: V is made as always and then resampled with the same displacement field, which that step keeps and
which is proven on the cell's I image; any other dewarp of its own is REFUSED.

A missing or repeated number, a mixed or draft version (--draft-ok: trial files), an input that already has the number, an
output that exists, a file that fails its content test or the header validation: REFUSED. A cell is written into
<dst>/<cell>/coadd_unchecked, which becomes coadd_final (Stokes I alone: coadd_stokes_i) when its content test has passed.
usage: coadd_numbers.py <src> <dst> <LST> --numbers <csv> [--leakage <csv>] [--stokes IV|I|V]
       [--scopes 18MHz ... Full] [--draft-ok]
"""
import argparse
import csv
import os
import shutil
import sys

import numpy as np
from astropy.io import fits

from exopipe.common import phase2_config as cfg
from exopipe.common.validate_fits_headers import validate_header
from exopipe.phase3.lib.masters.shflux import central_rms_jy

CARD, CARD_ERR, CARD_VER = 'HRSCALE', 'HRSCERR', 'HRSCVER'
I_IMAGES = ('I_deep_Taper_R0', 'I_deep_Taper_R075', 'I_deep_NoTaper_R0', 'I_deep_NoTaper_R075')
V_IMAGE, V_PARENT = 'V_deep_Taper_R0', 'I_deep_Taper_R0'
BANDS = ('Red', 'Green', 'Blue')
FLUX_VERSION = 'fluxcorr-v3-20261229'       # SHSCALE x FLUXCORR x HRSCALE; FLUXVER of every file made here
NEW, DONE, I_ONLY = 'coadd_unchecked', 'coadd_final', 'coadd_stokes_i'
IMAGES = {'IV': I_IMAGES + (V_IMAGE,), 'I': I_IMAGES, 'V': (V_IMAGE,)}
RMAX_TEST = 0.9                             # the wideband test reads pixels nearer to the field center than this (sine)


def _one_version(path, versions, draft_ok):
    if len(versions) != 1 or not next(iter(versions)).strip():
        raise RuntimeError(f'{path}: {len(versions)} versions, or none named; REFUSING')
    v = versions.pop()
    if 'draft' in v.lower() and not draft_ok:
        raise RuntimeError(f'{path} is a draft ({v}); REFUSING')
    return v


def read_numbers(path, draft_ok=False):
    """{(LST, subband): (number, error)}, version. Every row positive and finite, each cell once, one version."""
    out, versions = {}, set()
    with open(path) as fh:
        for r in csv.DictReader(fh):
            key, n, e = (r['lst'], r['band']), float(r['number']), float(r['number_err'])
            if key in out or not (np.isfinite(n) and n > 0 and np.isfinite(e) and e >= 0):
                raise RuntimeError(f'{path}: {key} repeated or not a positive number; REFUSING')
            out[key] = (n, e)
            versions.add(r['version'])
    return out, _one_version(path, versions, draft_ok)


def read_leakage(path, draft_ok=False):
    """{subband: (degree, largest radius, coefficients)} of the subbands to correct, version."""
    out, versions = {}, set()
    with open(path) as fh:
        for r in csv.DictReader(fh):
            c = np.array([float(x) for x in r['coefficients'].split()])
            d = int(r['degree'])
            rmax = float(r['rmax'])
            if len(c) != (d + 1) * (d + 2) // 2 or r['band'] in out or not np.all(np.isfinite(c)) or not 0 < rmax <= 1:
                raise RuntimeError(f"{path}: {r['band']} has {len(c)} coefficients for degree {d}, a value that is not usable, "
                                   f"or is repeated; REFUSING")
            out[r['band']] = (d, rmax, c)
            versions.add(r['version'])
    return out, _one_version(path, versions, draft_ok)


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


def _folder(dst, cell, v):
    """The folder of a finished member of the new version: coadd_final, or for a Stokes I image coadd_stokes_i while V is missing."""
    f = f'{dst}/{cell}/{DONE}'
    return f'{dst}/{cell}/{I_ONLY}' if v != V_IMAGE and not os.path.isdir(f) else f


def _number_of(dst, cell, scope, version):
    """(number, error) in the finished Stokes I images of a cell that gets its V image; made with another table, or dewarped
    after they were made (V would need the same displacement field): REFUSED."""
    if not os.path.isdir(f'{dst}/{cell}/{I_ONLY}') or os.path.exists(f'{dst}/{cell}/{DONE}'):
        raise RuntimeError(f'{dst}/{cell}: no cell with Stokes I alone to add V to; REFUSING')
    hs = [fits.getheader(f'{dst}/{cell}/{I_ONLY}/{v}_{scope}.fits') for v in I_IMAGES]
    if {(h[CARD], h[CARD_ERR], h[CARD_VER]) for h in hs} != {(hs[0][CARD], hs[0][CARD_ERR], version[:60])}:
        raise RuntimeError(f'{dst}/{cell}: its Stokes I images carry {hs[0][CARD_VER]}, not one number of {version}; REFUSING')
    return hs[0][CARD], hs[0][CARD_ERR], hs[0]


def _write_cell(folder, scope, images, number, err, version, note):
    """The new files of one cell from ``images`` = {image: (new pixels, installed header, installed pixels)}: the header (standard,
    stamped) gets the number, FLUXVER and the noise cards of the new pixels, and is validated after writing."""
    from exopipe.phase3.lib.masters.coadd_dewarp import name_after_dewarp
    cell = os.path.dirname(folder)
    if any(os.path.exists(f'{cell}/{f}') for f in (NEW, DONE) + ((I_ONLY,) if I_IMAGES[0] in images else ())):
        raise RuntimeError(f'{cell} exists; REFUSING to overwrite')
    os.makedirs(folder)
    ratio = {v: central_rms_jy(np.squeeze(d)) / central_rms_jy(np.squeeze(o)) for v, (d, _h, o) in images.items()}
    out = []
    for v, (d, hdr, _o) in images.items():
        for card, k in (('THERMNOI', ratio[v] if v == V_IMAGE else float(number)), ('IMGRMS', ratio[v])):
            if hdr.get(card) is not None:
                hdr[card] = (round(float(hdr[card]) * k, 9), hdr.comments[card])
        hdr['FLUXVER'] = (f"{FLUX_VERSION} = {str(hdr.get('FLUXVER', '')).split(' ')[0]} x {CARD}", 'flux scale in the pixels')
        hdr[CARD] = (round(float(number), 6), 'number of this LST hour and band, in the pixels')
        hdr[CARD_ERR] = (round(float(err), 6), f'random error of {CARD}')
        hdr[CARD_VER] = (version[:60], f'table of {CARD}')
        hdr['HISTORY'] = note
        name_after_dewarp(hdr)
        path = f'{folder}/{v}_{scope}.fits'
        fits.writeto(path, d.astype(np.float32), hdr)
        rep = validate_header(path, level='standard')
        if not rep.ok:
            raise RuntimeError(f'{path}: header validation failed: ' + '; '.join(str(e) for e in rep.errors[:4]) + '; REFUSING')
        out.append(path)
    return out


def _center_sine(h, shape):
    """Sine of the angle from the field center, for every pixel of a zenith-centered SIN image."""
    y, x = np.ogrid[:shape[0], :shape[1]]
    return np.hypot((x + 1 - h['CRPIX1']) * np.radians(h['CDELT1']), (y + 1 - h['CRPIX2']) * np.radians(h['CDELT2']))


def _bright_ratio(new, old, h):
    """new / old at the pixels of the installed image above 60 x its scatter, within RMAX_TEST of the field center."""
    a, b = np.squeeze(old).astype(np.float64), np.squeeze(new).astype(np.float64)
    s = 1.4826 * np.nanmedian(np.abs(a - np.nanmedian(a)))
    k = np.isfinite(a) & np.isfinite(b) & (np.abs(a) > 60 * s) & (_center_sine(h, a.shape) < RMAX_TEST)
    return b[k] / a[k]


def _dewarp_cards(h):
    """The cards that identify the master dewarp in an image: reference, anchors, scatter, date (MDWSTAT only says it was tried)."""
    return {k: h[k] for k in h if k.startswith('MDW') and k != 'MDWSTAT'}


def _new_field(dst, cell, scope):
    """The displacement field coadd_dewarp.py applied to the Stokes I images of a cell; a dewarp without its field: REFUSED."""
    from exopipe.phase3.lib.masters import coadd_dewarp as CDW
    field = CDW.field_of(dst, cell, scope)
    if field is None:
        raise RuntimeError(f'{cell}: its Stokes I images have a dewarp of their own, not that of the installed ones, and its field is not kept; REFUSING')
    return field


def _with_field(d, hdr, field, h_i):
    """V resampled with the field of the I images, with their dewarp cards."""
    from exopipe.phase3.lib.masters import coadd_dewarp as CDW
    if hdr.get('MDWARP'):
        raise RuntimeError('V already has a master dewarp; no dewarp on top of another; REFUSING')
    for k in _dewarp_cards(h_i):
        hdr[k] = (h_i[k], h_i.comments[k])
    hdr['MDWSTAT'] = (h_i['MDWSTAT'], h_i.comments['MDWSTAT'])
    hdr['HISTORY'] = 'mdewarp: resampled with the displacement field of the Stokes I images of this cell (coadd_dewarp.py)'
    return CDW.warp(d, field)


def new_subband(src, dst, lst, band, numbers, version, leakage, leak_version, stokes='IV'):
    """The plain images of one subband cell; returns the files written."""
    cell, images = f'{lst}_{band}', {}
    n, e = numbers[(lst, band)]
    if stokes == 'V':
        have, _e, h_i = _number_of(dst, cell, band, version)
        if abs(have / n - 1) > 1e-5:
            raise RuntimeError(f'{cell}: its Stokes I images have another number ({have}); REFUSING')
        field = _new_field(dst, cell, band) if _dewarp_cards(h_i) != _dewarp_cards(fits.getheader(f'{src}/{cell}/{DONE}/{V_PARENT}_{band}.fits')) else None
    for v in IMAGES[stokes]:
        hdr, old = _read(f'{src}/{cell}/{DONE}/{v}_{band}.fits')
        d = old
        if v == V_IMAGE and band in leakage:
            i = images[V_PARENT][2] if V_PARENT in images else _read(f'{src}/{cell}/{DONE}/{V_PARENT}_{band}.fits')[1]
            if np.squeeze(i).shape != np.squeeze(d).shape:
                raise RuntimeError(f'{cell}: V and its Stokes I image differ in shape; REFUSING')
            d = d - (leakage_map(hdr, np.squeeze(d).shape, *leakage[band]) * np.squeeze(i)).reshape(d.shape)
            hdr['LEAKVER'] = (leak_version[:60], 'I to V leakage map taken out, V - L x I')
            hdr['HISTORY'] = f'I to V leakage map L taken out: V - L x {V_PARENT}, before {CARD}'
        d = d * n
        if stokes == 'V' and field:
            d = _with_field(d, hdr, field, h_i)
        images[v] = (d, hdr, old)
    return _write_cell(f'{dst}/{cell}/{NEW}', band, images, n, e, version, f'{CARD}: installed co-add x {n:.4f}')


def wideband_members(src, dst, lst, scope, v):
    """(files, weights, subbands, their weights) of a wideband image: Red, Green, Blue from subbands, Full from those three."""
    from exopipe.phase3.lib.masters import pb_apply as PB
    weights, _used, _missing = PB.subband_weights(lst, PB.constituent_dates(f'{src}/{lst}_{scope}/{DONE}/{v}_{scope}.fits'), category='deep')
    sub = {b: [s for s in cfg.SUBBAND_BANDS[b] if weights.get(s, 0.0) > 0] for b in BANDS}
    members = {b: sum(weights[s] for s in sub[b]) for b in BANDS} if scope == 'Full' else {s: weights[s] for s in sub[scope]}
    if not members or min(members.values()) <= 0:
        raise RuntimeError(f'{lst} {scope} {v}: a member without weight {members}; REFUSING')
    subs = [s for b in (BANDS if scope == 'Full' else (scope,)) for s in sub[b]]
    w = np.array([weights[s] for s in subs])
    return [f"{_folder(dst, f'{lst}_{m}', v)}/{v}_{m}.fits" for m in members], list(members.values()), subs, w / w.sum()


def new_wideband(src, dst, lst, scope, numbers, version, leakage, leak_version, work, stokes='IV'):
    """The plain images of one wideband cell from the NEW images of its members."""
    from exopipe.phase2.phase2_science_agg import _stack_images
    cell, images = f'{lst}_{scope}', {}
    if stokes == 'V':
        have, have_e, h_i = _number_of(dst, cell, scope, version)
        field = _new_field(dst, cell, scope) if h_i.get('MDWARP') else None
    for v in IMAGES[stokes]:
        hdr, old = _read(f'{src}/{cell}/{DONE}/{v}_{scope}.fits')
        files, mw, subs, w = wideband_members(src, dst, lst, scope, v)
        lost = [os.path.basename(f) for f in files if not os.path.exists(f)]
        if lost:
            raise RuntimeError(f'{cell} {v}: members missing {lost}; REFUSING')
        os.makedirs(work, exist_ok=True)
        tmp = f'{work}/{cell}_{v}.fits'
        if not _stack_images(files, mw, tmp, f'{scope} from its corrected members'):
            raise RuntimeError(f'{cell} {v}: the stack was not made; REFUSING')
        with fits.open(tmp, memmap=False) as h:
            d = np.squeeze(h[0].data)
        os.remove(tmp)
        if d.shape != np.squeeze(old).shape:
            raise RuntimeError(f'{cell} {v}: shape {d.shape}, installed {np.squeeze(old).shape}; REFUSING')
        d = np.where(np.isfinite(np.squeeze(old)), d, np.nan)
        ne = np.array([numbers[(lst, s)] for s in subs])
        own = [k for k in hdr if k.startswith('MDW')]
        for k in own:
            del hdr[k]
        if own:
            hdr['HISTORY'] = (f'the installed {scope} image had a master dewarp of its own; this one is made from the co-adds of its '
                              f'members, each with its own dewarp where one was accepted: the master dewarp step measures it again')
        taken = [s for s in subs if s in leakage]
        if v == V_IMAGE and taken:
            hdr['LEAKVER'] = (leak_version[:60], 'I to V leakage map taken out, V - L x I')
            hdr['HISTORY'] = f'I to V leakage map taken out of {len(taken)} of {len(subs)} subbands: ' + ' '.join(taken)
        if stokes == 'V' and field:
            d = _with_field(d, hdr, field, h_i)
        images[v] = (d.reshape(old.shape), hdr, old)
    if stokes == 'V':
        return _write_cell(f'{dst}/{cell}/{NEW}', scope, images, have, have_e, version, f'{CARD}: that of the Stokes I images of this '
                           f'cell; V made from the V images of its {len(files)} corrected members')
    q = _bright_ratio(*(images['I_deep_Taper_R075'][k] for k in (0, 2, 1)))
    if q.size < 30:
        raise RuntimeError(f'{cell}: {q.size} bright pixels, the level cannot be measured; REFUSING')
    return _write_cell(f'{dst}/{cell}/{NEW}', scope, images, np.median(q), np.sqrt(np.sum((w * ne[:, 1]) ** 2)), version,
                       f'{CARD}: made from its {len(files)} corrected members ' + ' '.join(os.path.basename(f)[len(v) + 1:-5] for f in files)
                       + f'; number measured on bright pixels: holds the weighted mean of the subband numbers {w @ ne[:, 0]:.4f} and the step '
                       f'between the installed {scope} and the sum of its installed members {np.median(q) / (w @ ne[:, 0]):.4f}')


def _on_grid(d, h, h1, shape):
    """d (header h) at the pixels of a grid h1 with the same field center: linear interpolation, without the WCS library."""
    from scipy.ndimage import map_coordinates
    if abs(h['CRVAL1'] - h1['CRVAL1']) > 1e-6 or abs(h['CRVAL2'] - h1['CRVAL2']) > 1e-6:
        raise RuntimeError('members with different field centers; REFUSING')
    ax = [(np.arange(n) + 1 - h1[f'CRPIX{k}']) * h1[f'CDELT{k}'] / h[f'CDELT{k}'] + h[f'CRPIX{k}'] - 1 for n, k in zip(shape, (2, 1))]
    yy, xx = np.meshgrid(*ax, indexing='ij')
    return map_coordinates(d, [yy, xx], order=1, mode='constant', cval=np.nan)


def content_test(src, dst, lst, scope, numbers, leakage, stokes='IV'):
    """Reads the files back; a difference REFUSES. Subband: new = number x (installed - L x I) in every pixel, same NaN pixels
    (widebands: on the sky, the rim of 3 pixels at the horizon may turn blank).
    Wideband: new = weighted mean of its new members, calculated here without the stacking code, within RMAX_TEST of the field
    center (differences below 1e-5 of the brightest pixel; Full, where Red and Green are regridded: 2e-4). Returns {image:
    (median, scatter, pixels) of bright new / installed / HRSCALE} for the report."""
    from exopipe.phase3.lib.masters import coadd_dewarp as CDW
    res, fp = {}, CDW.field_path(dst, f'{lst}_{scope}')
    field = CDW.read_field(fp) if stokes == 'V' and os.path.exists(fp) else None
    rd = lambda p: (fits.getheader(p), np.squeeze(fits.getdata(p, memmap=False)).astype(np.float64))
    for v in IMAGES[stokes]:
        name = f'{lst}_{scope}/{NEW}/{v}_{scope}.fits'
        (h0, a), (h1, b) = rd(f'{src}/{lst}_{scope}/{DONE}/{v}_{scope}.fits'), rd(f'{dst}/{name}')
        sine = _center_sine(h1, b.shape)
        inner, sky = sine < RMAX_TEST, sine < 1 if scope not in cfg.ALL_SUBBANDS else np.ones(b.shape, bool)
        fa, fb = np.isfinite(a), np.isfinite(b)
        if scope not in cfg.ALL_SUBBANDS:       # a member's own dewarp moves its blank rim: up to 3 pixels at the horizon may turn blank
            rim = (sine > 1 - 3 * abs(np.radians(h1['CDELT1']))) & fa
            fa, fb = fa & ~rim, fb & ~rim
        if field is None and not np.array_equal(fa[sky], fb[sky]):
            raise RuntimeError(f'{dst}/{name}: NaN pixels differ from the installed image; REFUSING')
        if scope in cfg.ALL_SUBBANDS:
            want, limit, where = a, 1e-6, np.isfinite(b)
            if v == V_IMAGE and scope in leakage:
                want = a - leakage_map(h0, a.shape, *leakage[scope]) * rd(f'{src}/{lst}_{scope}/{DONE}/{V_PARENT}_{scope}.fits')[1]
            want = want * numbers[(lst, scope)][0]
            if field:
                want = CDW.warp(want, field)
                if not np.array_equal(np.isfinite(want), where):
                    raise RuntimeError(f'{dst}/{name}: NaN pixels differ from the resampled image; REFUSING')
        else:
            files, mw, _subs, _w = wideband_members(src, dst, lst, scope, v)
            want, limit = np.zeros(b.shape), 2e-4 if scope == 'Full' else 1e-5
            for f, w in zip(files, mw):
                h, d = rd(f)
                want += w / sum(mw) * (d if d.shape == b.shape else _on_grid(d, h, h1, b.shape))
            if field:
                want = CDW.warp(want, field)
            where = np.isfinite(b) & np.isfinite(want) & inner
            if where.sum() < 0.99 * (np.isfinite(b) & inner).sum():
                raise RuntimeError(f'{dst}/{name}: the members do not cover it; REFUSING')
        worst = float(np.max(np.abs(b[where] - want[where])) / np.max(np.abs(want[where])))
        if worst > limit:
            raise RuntimeError(f'{dst}/{name}: pixels differ from what they should be by {worst:.1e} of the peak; REFUSING')
        q = _bright_ratio(b, a, h1) / float(h1[CARD])
        res[v] = (float(np.median(q)), float(1.4826 * np.median(np.abs(q - np.median(q)))), q.size) if q.size else None
    return res


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('src')
    p.add_argument('dst')
    p.add_argument('lst')
    p.add_argument('--numbers', required=True)
    p.add_argument('--leakage', help='needed for V')
    p.add_argument('--work', required=True, help='node-local scratch folder')
    p.add_argument('--scopes', nargs='*', default=list(cfg.ALL_SUBBANDS) + list(BANDS) + ['Full'])
    p.add_argument('--stokes', choices=sorted(IMAGES), default='IV', help='I: without V, not a finished cell; V: added to such cells')
    p.add_argument('--draft-ok', action='store_true', help='accept tables whose version says draft: trial files only')
    a = p.parse_args(argv)
    if os.path.realpath(a.src) == os.path.realpath(a.dst) or os.path.realpath(a.dst).startswith(os.path.realpath(a.src) + '/'):
        raise RuntimeError('the new version needs a root of its own; REFUSING')
    numbers, version = read_numbers(a.numbers, a.draft_ok)
    if a.stokes != 'I' and not a.leakage:
        raise RuntimeError('Stokes V needs --leakage (a table without bands: no band is corrected); REFUSING')
    leakage, leak_version = read_leakage(a.leakage, a.draft_ok) if a.stokes != 'I' else ({}, '')
    lost = [b for b in cfg.ALL_SUBBANDS if (a.lst, b) not in numbers]
    if lost or set(leakage) - set(cfg.ALL_SUBBANDS):
        raise RuntimeError(f'{a.lst}: no number for {lost}, or a leakage map for an unknown band; REFUSING')
    print(f'{a.lst}: Stokes {a.stokes}; numbers {version}' + ('' if a.stokes == 'I' else f'; leakage map {leak_version} taken out in {sorted(leakage) or "no band"}'), flush=True)
    for s in a.scopes:
        nights = f'{a.src}/{a.lst}_{s}/{DONE}/weights.csv'
        if not os.path.exists(nights):
            raise RuntimeError(f'{nights} is missing; REFUSING')
        if s in cfg.ALL_SUBBANDS:
            new_subband(a.src, a.dst, a.lst, s, numbers, version, leakage, leak_version, a.stokes)
        else:
            new_wideband(a.src, a.dst, a.lst, s, numbers, version, leakage, leak_version, a.work, a.stokes)
        r = content_test(a.src, a.dst, a.lst, s, numbers, leakage, a.stokes)
        cell = f'{a.dst}/{a.lst}_{s}'
        if a.stokes == 'V':
            os.rename(f'{cell}/{NEW}/{V_IMAGE}_{s}.fits', f'{cell}/{I_ONLY}/{V_IMAGE}_{s}.fits')
            os.rmdir(f'{cell}/{NEW}')
            os.rename(f'{cell}/{I_ONLY}', f'{cell}/{DONE}')
        else:
            shutil.copyfile(nights, f'{cell}/{NEW}/weights.csv')
            os.rename(f'{cell}/{NEW}', f'{cell}/{I_ONLY if a.stokes == "I" else DONE}')
        print(f'{a.lst} {s}: written, read back, pixels as they should be; bright pixels new / installed / {CARD}: '
              + '; '.join(f'{v} ' + (f'{q[0]:.4f} (scatter {q[1]:.4f}, {q[2]} pixels)' if q else 'none') for v, q in r.items()), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
