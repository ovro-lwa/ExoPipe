#!/usr/bin/env python3
"""candinv/resolve.py — locate the FITS a candidate needs, across three trees.

  bundle   <BUNDLE_DIR>/rank{NN}_{lst}_{band}_{date}_{cadence}
           [_bin{iv}]_{Vresidual,Iresidual,Imaster}.fits   (discovery image —
           the deep wideband _clean residuals: lwacalim07 /data07 original + Lustre copy)
  PROD     /data07/gh/phase3/{lst}/{date}/P3_PROD/{scope}/{V,I}/{deep,10min}/
           {scope}_{S}_{cadence}_Taper_Robust+0.0_dewarped_{aligned,msub}_...fits
           (per-subband + 10-min spectra)
  phase2   /lustre/pipeline/exopipe/phase2/{lst}/{date}/Science_*/{scope}/{S}/
           {cadence}/...image[.pbcorr]_dewarped.fits   (sky images + epoch times)

All lookups are globs (timestamps vary) and return None when absent.
"""
import glob
from astropy.io import fits as _fits_nommap   # noqa: E402
_fits_nommap.conf.use_memmap = False   # never memory-map a Lustre file, also when run by path (R-GREGG-20261117-NO-MMAP-OF-LUSTRE-FILES-READ-OR-WRITE)
import os

from astropy.io import fits

from exopipe.common.image_names import of_kind
from . import config as C


# --- bundle (discovery products) -------------------------------------------
def _variant_token(path):
    """'Robust-0.75' or 'Robust-0' as written in a Phase-2 filename.

    Substring tests are unsafe here: 'Robust-0' is a prefix of
    'Robust-0.75', so `'Robust-0' in name` matches BOTH variants.
    """
    b = os.path.basename(path)
    return 'Robust-0.75' if 'Robust-0.75' in b else (
        'Robust-0' if 'Robust-0' in b else None)


def bundle_path(rank, lst, band, date, cadence, iv=None, kind='Vresidual'):
    binpart = f'_bin{int(iv)}' if (cadence == '10min' and iv not in (None, '')) else ''
    name = f'rank{int(rank):02d}_{lst}_{band}_{date}_{cadence}{binpart}_{kind}.fits'
    p = os.path.join(C.BUNDLE_DIR, name)
    return p if os.path.exists(p) else None


# --- PROD per-epoch residuals ----------------------------------------------
def prod_epoch_dir(lst, date, scope, stokes, cadence, label=None):
    return os.path.join(C.PROD_ROOT, lst, date, f'P3_{label or C.PROD_LABEL}',
                        scope, stokes, cadence)


def _labels_for(scope, cadence):
    """Which P3 label(s) to try, in order. WIDEBAND DEEP lives in REDO1 (PROD
    lacks it; project_rank48_and_prod_redo1); everything else in PROD. Fall back
    to the other label so a partial run still resolves what it has."""
    if scope in C.WIDEBANDS and cadence == 'deep':
        return [C.REDO1_LABEL, C.PROD_LABEL]
    return [C.PROD_LABEL, C.REDO1_LABEL]


def prod_residual(lst, date, scope, stokes, cadence, iv=None, kind='msub'):
    """kind in {'msub','aligned','nmsub'}. Returns one path or None. Wideband
    deep is sourced from REDO1, subbands + 10-min from PROD (auto-selected)."""
    if cadence == '10min' and iv not in (None, ''):
        pat = f'{scope}_{stokes}_10min_Taper_*_{kind}_LST{lst}_bin{int(iv)}_*.fits'
    elif cadence == 'deep':
        pat = f'{scope}_{stokes}_deep_Taper_*_{kind}_LST{lst}_*.fits'
    else:
        pat = f'{scope}_{stokes}_{cadence}_Taper_*_{kind}_LST{lst}_*.fits'
    for label in _labels_for(scope, cadence):
        d = prod_epoch_dir(lst, date, scope, stokes, cadence, label=label)
        hits = sorted(glob.glob(os.path.join(d, pat)))
        if hits:
            return hits[0]
    return None


def prod_tenmin_bins(lst, date, scope, stokes='V', kind='msub'):
    """Sorted list of (bin_index, path) for the 10-min residuals present."""
    d = prod_epoch_dir(lst, date, scope, stokes, '10min')
    out = []
    for p in glob.glob(os.path.join(
            d, f'{scope}_{stokes}_10min_Taper_*_{kind}_LST{lst}_bin*_*.fits')):
        base = os.path.basename(p)
        for tok in base.split('_'):
            if tok.startswith('bin') and tok[3:].isdigit():
                out.append((int(tok[3:]), p))
                break
    return sorted(out)


def prod_dates_for_lst(lst):
    """All dates with a PROD per-epoch tree at this LST (for the T4 escalation)."""
    base = os.path.join(C.PROD_ROOT, lst)
    out = []
    for d in sorted(glob.glob(os.path.join(base, '20*'))):
        if os.path.isdir(os.path.join(d, f'P3_{C.PROD_LABEL}')):
            out.append(os.path.basename(d))
    return out


# --- phase-2 sky images + epoch times --------------------------------------
def phase2_image(lst, date, scope, stokes, cadence, prefer_pbcorr=False):
    """A dewarped Phase-2 sky image (Taper, Robust-0) for the I counterpart and
    for sourcing conformant epoch times. Returns one path or None."""
    sci = sorted(glob.glob(os.path.join(C.PHASE2_ARCHIVE, lst, date,
                                        'Science_*', scope, stokes, cadence)))
    if not sci:
        sci = sorted(glob.glob(os.path.join(C.PHASE2_FAST, lst, date,
                                            'Science_*', scope, stokes, cadence)))
    for d in sci:
        # legacy subband: {scope}-{S}-Taper-...-image[.pbcorr]_dewarped.fits
        # wideband: {scope}_{S}_{cadence}_Taper_Robust-0_..._dewarped_...fits
        pats = []
        if prefer_pbcorr:
            pats += [f'{scope}*Taper*Robust-0*pbcorr*dewarped*.fits',
                     f'{scope}*Taper*Robust*0*pbcorr*dewarped*.fits']
        pats += [f'{scope}*Taper*Robust-0*dewarped*.fits',
                 f'{scope}*Taper*Robust*0*dewarped*.fits']
        for pat in pats:
            hits = [h for h in of_kind(sorted(glob.glob(os.path.join(d, pat))))
                    if 'pbcorr' in h or not prefer_pbcorr]
            if hits:
                return hits[0]
    return None


def phase2_subband_image(lst, date, scope, stokes, cadence, iv=None):
    """Dewarped Phase-2 sky image for ONE subband/cadence/bin (gap-fill when a
    Phase-3 residual is absent). 10-min bins are chronological -> index by iv
    (lexical sort = chronological, timestamps zero-padded). Returns one path/None.
    Phase-2 images are NOT master-subtracted; safe for Stokes V (the V sky is
    sparse), use with care for I."""
    for base in (C.PHASE2_ARCHIVE, C.PHASE2_FAST):
        for d in sorted(glob.glob(os.path.join(base, lst, date, 'Science_*',
                                               scope, stokes, cadence))):
            imgs = [h for h in sorted(glob.glob(os.path.join(d, '*image_dewarped.fits')))
                    if 'pbcorr' not in os.path.basename(h)]
            # VARIANT SELECTION (fixed 2026-09-02). This returned imgs[0],
            # and lexical sort puts NoTaper-Robust-0 FIRST for Stokes I
            # ('NoTaper' < 'Taper') — never the survey variant, and the
            # variant most likely to hold a diverged CLEAN (values to 1e19
            # Jy/beam; see R-READMIT-CLEAN-DIVERGENCE and
            # R-SEARCH-SANITY-GATE-10X). Reading the wrong variant produced
            # three false alarms in one session before it was caught.
            # The transient survey uses I = Taper Robust-0.75 and
            # V = Taper Robust-0 (R-VARIANT-DOC; Gregg 2026-09-02) — select
            # that explicitly and fall back only if it is genuinely absent.
            _want = ('Robust-0.75' if stokes == 'I' else 'Robust-0')
            _survey = [h for h in of_kind(imgs)
                       if _variant_token(h) == _want]
            if _survey:
                imgs = _survey
            if not imgs:
                continue
            if cadence == '10min' and iv is not None:
                return imgs[int(iv)] if 0 <= int(iv) < len(imgs) else None
            return imgs[0]
    return None


def v_spectrum_image(lst, date, scope, cadence, iv=None):
    """Stokes-V image for the spectrum/photometry: PROD/REDO1 master-subtracted
    residual if present, else the Phase-2 dewarped V sky image (V sky is sparse,
    so a sound fallback; project_rank48_and_prod_redo1). Returns (path, source)
    where source in {'prod_msub','phase2_v_sky', None}."""
    p = prod_residual(lst, date, scope, 'V', cadence, iv, 'msub')
    if p:
        return p, 'prod_msub'
    p = phase2_subband_image(lst, date, scope, 'V', cadence, iv)
    if p:
        return p, 'phase2_v_sky'
    return None, None


def frame_times(path):
    """(start_iso, end_iso, inttime_s) of a frame's OWN time block: DATE-OBS, DATE-END, INTTIME (else DURATION).
    (None, None, None) when the frame is absent or lacks DATE-OBS or DATE-END."""
    try:
        h = fits.getheader(path, memmap=False)
    except Exception:
        return None, None, None
    start, end, it = h.get('DATE-OBS'), h.get('DATE-END'), h.get('INTTIME', h.get('DURATION'))
    if not (start and end):
        return None, None, None
    return start, end, (float(it) if it is not None else None)


def epoch_times(lst, date, scope, cadence, frame=None):
    """(start_iso, end_iso, inttime_s) for conformant per-epoch header stamping of a follow-up product.

    10min: the OWN time block of ``frame``, the discovery frame the products are cut from (the bundle residual of the
    candidate's bin; every product carries its own time block). Before 2026-12-11 this took the night's FIRST Phase-2
    10-minute image for every bin. No frame or no block in it: (None, None, None), and the dossier writes no conformant
    FITS. deep: a Phase-2 deep image's header (V, else I) - the _clean/master/bundle headers of deep products are
    incomplete and carry the co-add date, so deep time comes from Phase-2."""
    if cadence == '10min':
        return frame_times(frame) if frame else (None, None, None)
    for s in ('V', 'I'):
        p = phase2_image(lst, date, scope, s, cadence)
        if p is None:
            continue
        try:
            h = fits.getheader(p)
            start = h.get('DATE-OBS')
            end = h.get('DATE-END')
            it = h.get('INTTIME', h.get('DURATION'))
            if start:
                return start, end, (float(it) if it is not None else None)
        except Exception:
            pass
    return None, None, None


def phase2_10min_images(lst, date, scope, stokes):
    """Every dewarped Phase-2 10-minute sky image (Taper, Robust-0, not pbcorr) of one night, scope and Stokes, from the
    first Phase-2 root (archive, then fast) that holds the night's 10-minute directory, with its header: [(path, header)]."""
    for base in (C.PHASE2_ARCHIVE, C.PHASE2_FAST):
        sci = sorted(glob.glob(os.path.join(base, lst, date, 'Science_*', scope, stokes, '10min')))
        if not sci:
            continue
        out = []
        for d in sci:
            for pat in (f'{scope}*Taper*Robust-0*dewarped*.fits', f'{scope}*Taper*Robust*0*dewarped*.fits'):
                hits = [h for h in of_kind(sorted(glob.glob(os.path.join(d, pat)))) if 'pbcorr' not in os.path.basename(h)]
                if hits:
                    out += [(h, fits.getheader(h, memmap=False)) for h in hits]
                    break
        return out
    return []


def epoch_frequency(lst, date, scope, stokes, cadence, times=None):
    """The night's own frequency for a follow-up product made from one night's image (Gregg 2026-12-11: "a product made
    from one night's image carries that image's own frequency"), as core/products.write_standard_header's ``freq``.

    deep: the night's Phase-2 deep image of this Stokes (phase2_image). 10min: the ONE Phase-2 10-minute image of this
    night and Stokes whose time midpoint lies inside ``times`` (the discovery frame's own block, epoch_times). Refused
    (OwnFrequencyRefused) when there is no such image, more than one, or it has no usable frequency: never cfg's band
    center in its place."""
    from exopipe.phase3.core import products as pp
    from astropy.time import Time
    tag = f'{lst} {date} {scope} {stokes} {cadence}'
    if cadence == 'deep':
        p = phase2_image(lst, date, scope, stokes, 'deep')
        if p is not None:
            return pp.own_frequency(fits.getheader(p, memmap=False), p)
    elif cadence == '10min' and times and times[0] and times[1]:
        t0, t1 = Time(times[0], scale='utc').mjd, Time(times[1], scale='utc').mjd
        inside = []
        for p, h in phase2_10min_images(lst, date, scope, stokes):
            if h.get('DATE-OBS') and h.get('DATE-END'):
                mid = 0.5 * (Time(h['DATE-OBS'], scale='utc').mjd + Time(h['DATE-END'], scale='utc').mjd)
                if t0 <= mid <= t1:
                    inside.append((p, h))
        if len(inside) == 1:
            return pp.own_frequency(inside[0][1], inside[0][0])
        if inside:
            raise pp.OwnFrequencyRefused(f'{tag} {times[0]}..{times[1]}: {len(inside)} Phase-2 10-minute images lie inside '
                                         f'the frame ({", ".join(os.path.basename(x) for x, _ in inside)}) - REFUSING')
        tag += f' {times[0]}..{times[1]}'
    raise pp.OwnFrequencyRefused(f'{tag}: no Phase-2 image of this night to take the frequency from - REFUSING '
                                 f'(no cfg band center)')


# --- warp screens (T5 snapshot dewarping) ----------------------------------
def warp_screen(lst, date, scope):
    for base in (C.PHASE2_FAST, C.PHASE2_ARCHIVE):
        hits = sorted(glob.glob(os.path.join(
            base, lst, date, 'Science_*', 'Dewarp_Diagnostics', 'maps',
            f'{date}_{lst}_{scope}_warp_screen.fits')))
        if hits:
            return hits[0]
    return None


# --- scope iteration helpers -----------------------------------------------
def spectrum_scopes(cadence):
    """Scopes to sweep for the spectrum: subbands always (richest), widebands
    where present. Deep wideband per-epoch may be absent (only bundle has it)."""
    return C.SUBBANDS + C.WIDEBANDS
