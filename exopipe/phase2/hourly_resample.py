"""Resampling of the one-hour images in the Phase 2 dewarp: a cubic spline in place of linear interpolation.

Gregg 2026-12-27 ("And 1-3 are approved!", decision 3 of the deep imaging document: cubic instead of linear in the hourly
dewarp; the multiquadric shift field stays). Linear interpolation between pixels lowers the peaks of compact sources and
the noise; the multi-night dewarp of Phase 3 has used the same spline since 2026-10-05 (lib/dewarp/master_dewarp.resample).

A step of its own, run by phase2_controller after the cascade (cascade_dewarp.run_cascade_dewarping) is complete: every
one-hour image the cascade dewarped (<subband>/<I or V>/deep/*_dewarped.fits) is made again from its undewarped image and
the shift field the cascade saved (Dewarp_Diagnostics/maps/*_warp_screen.fits). The cascade itself is unchanged, so the
shift fields, the 10-minute images and the snapshots are the same as before, bit for bit. An image says how it was made in
the card DWINTERP; an hour dewarped before this change has no such card."""
import glob
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates

CARD = 'DWINTERP'
METHOD = 'cubic-spline'
SAME_IMAGE = 1e-3       # largest rms difference, over the image's rms, between the cascade's image and the one remade from the
                        # saved shift field with the cascade's own linear interpolation


class ResampleRefused(RuntimeError):
    """The hour's images cannot be resampled from what the cascade left."""


def resample(data, screen_x, screen_y, linear):
    """output[y, x] = input[y + screen_y, x + screen_x] with a cubic spline (scipy map_coordinates order 3), NaN exactly
    where ``linear``, the image of cascade_dewarp.apply_warp, has NaN: the blanked area is unchanged."""
    ny, nx = data.shape
    grid_y, grid_x = np.mgrid[0:ny, 0:nx]
    out = map_coordinates(np.nan_to_num(data, nan=0.0), [grid_y + screen_y, grid_x + screen_x],
                          order=3, mode='constant', cval=0.0)
    out[~np.isfinite(linear)] = np.nan
    return out


def _dewarped(work_dir, subband):
    return sorted(p for pol in 'IV' for p in glob.glob(os.path.join(work_dir, subband, pol, 'deep', '*_dewarped.fits')))


def _shift_field(work_dir, subband):
    """The shift-field file of a subband, or None (the optical-flow method writes none)."""
    found = [p for p in glob.glob(os.path.join(work_dir, 'Dewarp_Diagnostics', 'maps', f'*{subband}_warp_screen.fits'))
             if os.path.basename(p)[:-len(f'{subband}_warp_screen.fits')][-1:] in ('', '_')]
    if len(found) > 1:
        raise ResampleRefused(f'{subband}: {len(found)} shift fields in {work_dir}')
    return found[0] if found else None


def remove_resampled(work_dir, subbands, logger):
    """Before the cascade of a rerun in the same work directory: remove the one-hour images this step made there, so the
    cascade makes its own again instead of keeping them. Returns the number removed."""
    mine = [p for sb in subbands for p in _dewarped(work_dir, sb) if CARD in fits.getheader(p)]
    for p in mine:
        os.remove(p)
    if mine:
        logger.info(f'Hourly resampling: {len(mine)} dewarped images of an earlier run removed, the cascade makes them again')
    return len(mine)


def _resample_file(path, field):
    from exopipe.phase2.cascade_dewarp import _writeto_atomic, apply_warp
    with fits.open(field, memmap=False) as h:
        screen_x, screen_y = h['SCREEN_X'].data, h['SCREEN_Y'].data
    with fits.open(path, memmap=False) as h:
        linear, header = h[0].data.squeeze(), h[0].header.copy()
    if CARD in header:
        raise ResampleRefused(f'already resampled ({CARD} = {header[CARD]})')
    with fits.open(path.replace('_dewarped.fits', '.fits'), memmap=False) as h:
        data = h[0].data.squeeze()
    again = apply_warp(data, screen_x, screen_y)
    if again is None or again.shape != linear.shape:
        raise ResampleRefused(f'image {data.shape}, shift field {screen_x.shape}')
    both = np.isfinite(again) & np.isfinite(linear)
    rms = np.std(linear[both], dtype=float) if both.any() else 0.
    if both.sum() < .999 * np.isfinite(linear).sum() or not np.std((again - linear)[both], dtype=float) <= SAME_IMAGE * rms:
        raise ResampleRefused(f'{os.path.basename(field)} is not the shift field this image was made with')
    header[CARD] = (METHOD, 'hourly dewarp: spline order 3, NaN area of order 1')
    _writeto_atomic(path, resample(data, screen_x, screen_y, linear), header)


def resample_hour(work_dir, subbands, logger, max_workers=8):
    """Make every dewarped one-hour image of the work directory again with the spline. A subband without a shift field was
    dewarped by optical flow, or not at all: its images are left as they are and named in the log. Refuses the hour when any
    other image cannot be made. Returns the number of images made."""
    todo, left = [], []
    for sb in subbands:
        images = _dewarped(work_dir, sb)
        field = _shift_field(work_dir, sb) if images else None
        if field:
            todo += [(p, field) for p in images]
        elif images:
            left.append(sb)
    failed = []
    if todo:
        with ProcessPoolExecutor(max_workers=max(1, min(max_workers, len(todo)))) as pool:
            jobs = [(p, pool.submit(_resample_file, p, field)) for p, field in todo]
            for p, job in jobs:
                try:
                    job.result()
                except Exception as e:
                    failed.append(f'{os.path.relpath(p, work_dir)}: {e}')
    if failed:
        raise ResampleRefused(f'{len(failed)} of {len(todo)} hour images not resampled, e.g. ' + '; '.join(failed[:3]))
    logger.info(f'Hourly resampling: {len(todo)} dewarped hour images made with a cubic spline'
                + (f'; no shift field (optical flow), left as they are: {", ".join(left)}' if left else ''))
    return len(todo)
