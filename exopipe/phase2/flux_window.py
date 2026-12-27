"""The flux-scale test of a subband's hour image, before the hour is dewarped, stacked, measured or searched.

Phase 3 measures the flux scale of every night against the deep Master of its LST hour and subband, and keeps a night outside
the ratified window out of the Masters (lib/masters/membership.py, stage 3: 0.7-1.6; from 0.35 at 18 MHz and from 0.55 at 23
and 27 MHz). A night whose calibration no longer fits the array fails it (2026-12-11, LST 00h-11h: 0.03-0.3), and passes the
dirty-image test, which reads the noise. Gregg 2026-12-27: "After flux-scale alignment, it gets rejected if noise is outside
allowed range or if the flux scale correction is outside the allowed range. Those are Phase 3 QA tests that already exist.
Please review - they can be moved to Phase 1 or 2 if needed." The noise test stays in Phase 3, where every search applies it
per Stokes to new nights as well.

Here the same function measures the same image (Stokes I, Taper, Robust -0.75), against the archived installed Master divided
by the flux factor in its pixels, which is the reference that Phase 3 takes for a new night. A subband outside the window, or
whose scale cannot be measured (fewer than 5 usable sources; Gregg 2026-10-02), is refused.

The image is Phase 1's, not dewarped yet, so that a failed subband is never a reference of the dewarping. The dewarping lowers
the peaks of sources: this image reads higher than Phase 3's record, by 10 % in the median and 21 % at most in 99 of 100. On 2,311 archived night-bands (15 subbands,
8 LST hours, 69 nights) the verdict equals the record in 2,307; 2 are refused only here and 2 only by the record, all near a limit.
"""
import csv
import glob
import os

MIN_SOURCES = 5            # measure_flux_scale returns 1.0, not a measurement, below this number
# Why a subband cannot be tested (no commas: these reach CSV records)
NO_IMAGE = 'no Stokes I Taper Robust -0.75 image'
NO_MASTER = 'no deep Master of this LST and subband'
OTHER_GRID = 'its image is not on the grid of the Master'
FIELDS = ('subband', 'verdict', 'scale', 'sources', 'lower', 'upper', 'image', 'master')


def master_path(lst, subband):
    """The archived installed Master (Stokes I, Taper, Robust -0.75) of a cell, or None for a cell without Masters (13 MHz).
    A cell with Masters but not exactly one of this kind raises (hybrid.stack.StackRefusal)."""
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.hybrid.stack import archived_input
    if not os.path.isdir(os.path.join(CFG.hybrid.ARCHIVE_MASTERS, lst, subband)):
        os.listdir(CFG.hybrid.ARCHIVE_MASTERS)     # an archive that cannot be read raises: it is not a cell without Masters
        return None
    return archived_input(f'I_deep_Taper_R075_{subband}.fits', lst, subband)


def flux_scale(image, master):
    """(scale, number of sources): the image's flux over the Master's, measured as Phase 3 measures it for the window
    (coadd.measure_flux_scale, its default reading); None for an image on another grid (archived nights of before 2024-12-27)."""
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS
    from exopipe.phase3.lib.masters import coadd, flux_correction
    with fits.open(master, memmap=False) as h:
        ref, rh = np.squeeze(h[0].data).astype(float), h[0].header
    with fits.open(image, memmap=False) as h:
        data, dh = np.squeeze(h[0].data).astype(float), h[0].header
    factor = flux_correction.pixel_factor(rh)
    if not factor:
        raise RuntimeError(f'{master} carries no flux scale (SHSCALE)')
    d_ra = (dh['CRVAL1'] - rh['CRVAL1'] + 180) % 360 - 180
    if data.shape != ref.shape or abs(d_ra) > 1e-3 or abs(dh['CRVAL2'] - rh['CRVAL2']) > 1e-3:
        return None
    ref /= factor
    blank = ~np.isfinite(ref) | (ref == 0) | ~np.isfinite(data) | (data == 0)
    ref[~np.isfinite(ref)] = 0
    data[~np.isfinite(data)] = 0
    _, coeffs, n = coadd.measure_flux_scale(data, ref, WCS(rh).celestial, rh['BMAJ'] / abs(rh['CDELT2']), blank,
                                            coadd.get_midpoint_time(dh, image))
    return float(coeffs[0]), n


def refused_subbands(lst, subband_dirs, rows=None):
    """{subband: reason} of the subbands in {subband: Phase 1 directory} that fail the test. A subband that cannot be tested
    (NO_IMAGE, OTHER_GRID, NO_MASTER) is refused when the defect is one of v2's own Phase 1 run (it holds ATTEMPT_RECORD, and
    the Master exists), as for the dirty-image test; else it is used, and recorded. rows (a dict, when given) receives
    {subband: FIELDS row} for every subband."""
    from exopipe.common.exclusions import ATTEMPT_RECORD
    from exopipe.phase3.lib.masters.membership import qa3_inside, qa3_window
    out = {}
    for sb, d in subband_dirs.items():
        images = sorted(p for p in glob.glob(f'{d}/I/deep/{sb}-I-Deep-Taper-Robust-0.75-image-*.fits') if 'pbcorr' not in p)
        master, (lo, hi) = master_path(lst, sb), qa3_window(sb)
        got = flux_scale(images[0], master) if images and master else None
        if got is None:
            why = NO_MASTER if master is None else OTHER_GRID if images else NO_IMAGE
            verdict, scale, n = 'not tested: ' + why, '', ''
            if master and os.path.exists(os.path.join(d, ATTEMPT_RECORD)):
                out[sb] = f'flux-scale test: {why}'
        else:
            scale, n = f'{got[0]:.5f}', got[1]
            verdict = 'too few sources' if n < MIN_SOURCES else 'inside' if qa3_inside(sb, got[0]) else 'outside'
            if n < MIN_SOURCES:
                out[sb] = f'flux-scale test: not measurable ({n} usable sources; {MIN_SOURCES} needed)'
            elif verdict == 'outside':
                out[sb] = f'flux-scale test: {got[0]:.3f} of the flux of the Master is outside {lo:g}-{hi:g}'
        if rows is not None:
            rows[sb] = (sb, verdict, scale, n, lo, hi, images[0] if images else '', master or '')
    return out


def write_rows(path, rows):
    """The rows of refused_subbands as a CSV file (FIELDS), by subband."""
    with open(path, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        w.writerows(rows[sb] for sb in sorted(rows, key=lambda x: int(x.replace('MHz', ''))))
