"""Resampling of the one-hour images in the Phase 2 dewarp: a cubic spline in place of linear interpolation.

Gregg 2026-12-27 ("And 1-3 are approved!", decision 3 of the deep imaging document: cubic instead of linear in the hourly
dewarp; the multiquadric shift field stays). Linear interpolation between pixels lowers the peaks of compact sources and
the noise; the multi-night dewarp of Phase 3 has used the same spline since 2026-10-05 (lib/dewarp/master_dewarp.resample).

A step of its own, run by phase2_controller after the cascade (cascade_dewarp.run_cascade_dewarping) is complete: every
one-hour image the cascade dewarped (<subband>/<I or V>/deep/*_dewarped.fits, and <subband>/I/diffuse) is made again from
its undewarped image and the shift field the cascade saved (Dewarp_Diagnostics/maps/*_warp_screen.fits). The cascade itself
is unchanged, so the shift fields, the 10-minute images and the snapshots are the same as before, bit for bit. An image says
how it was made in the card DWINTERP; an hour dewarped before this change has no such card.

The 10-minute images stay linear. A cubic hour image minus a linear 10-minute image leaves 3.5 to 9.2 percent of every
source's peak (measured 2026-12-27 at 23-82 MHz; two images of one kind: 1.2 percent or less), so every step that takes the
difference gets its hour image from hour_image_for_difference."""
import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from astropy.io import fits
from scipy.ndimage import map_coordinates

CARD = 'DWINTERP'
METHOD = 'cubic-spline'
MIXED = 'mixed'         # of a band stack whose members were not all made in one way
NOT_RESAMPLED = 'none'  # of a night in a multi-night co-add, or of a band stack, whose images were not dewarped in Phase 2
SAME_IMAGE = 1e-3       # largest rms difference, over the image's rms, between the cascade's image and the one remade from the
                        # saved shift field with the cascade's own linear interpolation


class ResampleRefused(RuntimeError):
    """The hour's images cannot be resampled from what the cascade left."""


class CoaddRefused(RuntimeError):
    """The nights of a co-add were not all resampled in the same way in their hourly dewarp."""


class DifferenceRefused(RuntimeError):
    """The hour image and the 10-minute image were not resampled in the same way, and the hour image cannot be made again."""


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
    return sorted(p for folder in ('I/deep', 'V/deep', 'I/diffuse')
                  for p in glob.glob(os.path.join(work_dir, subband, folder, '*_dewarped.fits')))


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


def stack_card(header, members):
    """The card of a band stack (header) from the headers of its members: theirs when they agree, MIXED when they do not. A member
    that was not dewarped lost nothing to interpolation and goes with either."""
    kinds = {h.get(CARD) for h in members}
    if len(kinds) > 1:
        kinds.discard(NOT_RESAMPLED)
    if len(kinds) > 1:
        header[CARD] = (MIXED, 'members resampled in different ways in the hourly dewarp')
    elif kinds == {None}:
        header.remove(CARD, ignore_missing=True)
    else:
        header[CARD] = (kinds.pop(), header.comments[CARD] if CARD in header else 'hourly dewarp')


def image_card(header, path, image_header):
    """The card of what is made of one Phase 2 image (header: a member of a band stack, a night's regridded or aligned image): that
    image's own card; NOT_RESAMPLED for a subband image that was not dewarped ("...-image.fits"); no card for one dewarped with
    linear interpolation. A band stack without a card is of the time before it: some of its members can be linear whatever its
    name says, so it counts as linear. Never the card of the template that the header was copied from."""
    name = os.path.basename(str(path))
    own = (image_header[CARD], image_header.comments[CARD]) if CARD in image_header else None
    if own is None and '-image' in name and 'dewarped' not in name:
        own = (NOT_RESAMPLED, 'not dewarped in Phase 2')
    header.remove(CARD, ignore_missing=True)
    if own:
        header[CARD] = own


def coadd_card(header, nights):
    """The card of a multi-night co-add (header) from its nights, {path: header}. Refuses linear nights with cubic ones, and a
    band image whose own members differ: a night minus such a co-add leaves a part of every source that changes from night to
    night. An image that was not dewarped lost nothing to interpolation and goes with either."""
    kinds = {}
    for path, h in nights.items():
        kinds.setdefault(h.get(CARD), []).append(os.path.basename(path))
    kinds.pop(NOT_RESAMPLED, None)
    if len(kinds) > 1 or MIXED in kinds:
        raise CoaddRefused('the one-hour images of these nights were not resampled in the same way (' + '; '.join(
            f'{k or "linear"}: {len(v)}, e.g. {", ".join(v[:3])}' for k, v in kinds.items()) + ') - no co-add made, REFUSING')
    header.remove(CARD, ignore_missing=True)
    if kinds and None not in kinds:
        header[CARD] = (next(iter(kinds)), 'hourly dewarp of all nights')


def _kind(header):
    """The card of an image in a difference: a band stack that was not dewarped is no other kind than a linear one, as before it
    had a card."""
    return None if header.get(CARD) == NOT_RESAMPLED else header.get(CARD)


def difference_refusal(hour_path, hour_header, tenmin_header):
    """Why the difference of these two images cannot be taken, or None. Reads no image."""
    hour, tenmin = _kind(hour_header), _kind(tenmin_header)
    if hour == tenmin != MIXED:
        return None
    folder = os.path.normpath(hour_path).split(os.sep)[-4:-3]
    said = (f'{os.path.basename(hour_path)}: resampled by {hour or "linear interpolation"}, the 10-minute image by '
            f'{tenmin or "linear interpolation"}; their difference would leave several percent of every source')
    if not folder or not re.fullmatch(r'\d+MHz', folder[0]):
        return f'{said}, and a band stack is not made again for it'
    if hour != METHOD or tenmin is not None or not hour_path.endswith('_dewarped.fits'):
        return f'{said}, and only the linear image of a subband can be made again'
    return None


def hour_image_for_difference(hour_path, hour_data, hour_header, tenmin_header):
    """The hour image to subtract from a 10-minute image, as (data, header): the image given when both were resampled in the
    same way; when the hour image of a subband has the spline and the 10-minute image has not, the cascade's linear hour
    image, made again in memory from the undewarped image and the saved shift field. Raises DifferenceRefused otherwise."""
    from exopipe.phase2.cascade_dewarp import apply_warp
    why = difference_refusal(hour_path, hour_header, tenmin_header)
    if why:
        raise DifferenceRefused(why)
    if _kind(hour_header) == _kind(tenmin_header):
        return hour_data, hour_header
    name, plain = os.path.basename(hour_path), hour_path.replace('_dewarped.fits', '.fits')
    parts = os.path.abspath(hour_path).split(os.sep)
    field = _shift_field(os.sep.join(parts[:-4]), parts[-4])
    if field is None or not os.path.exists(plain):
        raise DifferenceRefused(f'{name}: the linear image cannot be made again without '
                                + ('its shift field' if field is None else os.path.basename(plain)))
    with fits.open(field, memmap=False) as h:
        screen_x, screen_y = h['SCREEN_X'].data, h['SCREEN_Y'].data
    with fits.open(plain, memmap=False) as h:
        linear = apply_warp(h[0].data.squeeze(), screen_x, screen_y)
    if linear is None or linear.shape != hour_data.shape or (np.isfinite(linear) != np.isfinite(hour_data)).any():
        raise DifferenceRefused(f'{name}: {os.path.basename(field)} is not the shift field this image was made with')
    header = hour_header.copy()
    header.remove(CARD)
    return linear.astype(hour_data.dtype), header
