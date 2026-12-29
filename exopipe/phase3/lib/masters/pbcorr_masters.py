#!/usr/bin/env python3
"""CANONICAL PB correction of ALL Phase-3 deep masters (Gregg ruling
2026-07-11: PB correction moves into the main pipeline; the time-integrated
PB library is the single canonical method per PB_CORRECTION_HANDOFF.md §3;
the snapshot pb_correct products are superseded and RE-DERIVED here).

For every wideband cell ($P3_COADD_ROOT/{lst}_{band}) and every
subband cell (/data07/gh/phase3/coadd_sb/{lst}_{sb}), for every sane deep
master variant (I Taper/NoTaper x R0/R075 + V Taper_R0):
  - derive the 60-min time-integrated PB (pb_apply.wideband_pb: QA-weighted
    subband combination for bands, stored deep map for subbands),
  - write {stem}_pbcorr_{scope}.fits (intrinsic Jy/beam; overwrites the
    superseded snapshot-corrected file if present),
  - write the cell's PB maps, ONE PER ROBUST WEIGHTING (PB step 2, 2026-10-01): coadd_final/PB_deep_{scope}.fits with the
    I Taper Robust 0 beam (Robust 0 products) and coadd_final/PB_deep_R075_{scope}.fits with the survey master's beam
    (Robust -0.75 products); each sibling divides by the map of its own robust weighting.
Provenance: PBCORR/PBFLOOR/PBLIBV (pb_apply) + PBMETHOD/PBWINDOW/BEAMMOD.
Skips corrupt masters (maxabs > 1e6) and logs them.
Usage: python phase3_pbcorr_masters.py [wideband|subband|all]
"""
from exopipe.phase3.config import coadd_root
import sys
_ARGV = list(sys.argv); sys.argv = ['pbmasters']
import os, re, glob
import numpy as np
from astropy.io import fits
from exopipe.phase3.lib.masters import pb_apply as PB
sys.argv = _ARGV              # restore after import-protection clobber

# v2-rebuild campaign (Gregg close-out 2026-08-29): PB siblings must be
# regenerated for the rebuilt cell roots; override via the same env var the
# search fleet uses; NO wideband default since 2026-09-04
WB_ROOT = os.environ.get('P3_COADD_ROOT')   # NO default (Gregg 2026-09-04); coadd_root() at use
SB_ROOT = os.environ.get('P3_COADD_SB_ROOT', '/data07/gh/phase3/coadd_sb')
VARIANTS = ['I_deep_Taper_R0', 'I_deep_Taper_R075', 'I_deep_NoTaper_R0',
            'I_deep_NoTaper_R075', 'V_deep_Taper_R0',
            # the cleaned Stokes V master (vclean_masters; the Stokes V mosaic input) divides by the same Robust 0 map: left
            # out until 2026-10-03, so PB step 2's map rewrite (2026-10-01) left 19 of its siblings stale by up to 5.6 per
            # cent (ledger RESULT-FLUX-REBAKE-CONTENT-TEST; Gregg "preamble approved")
            'V_deep_Taper_R0_clean']
BEAMMOD = 'OVRO-LWA_MROsoil_updatedheight.h5'
PEAK_CHROM_VERSION = 'bs-sqbp-sin-v1'      # card PBCHROM of the maps of a peak's smearing loss (empirical beam)

def dewarped_map(old_cf, scope, lst, bsrc, rob, new):
    """The new beam map of a master-dewarped subband: the installed map of old_cf, which carries the cell's dewarp screen, times
    (new map / old map), both without the screen. The ratio changes by a few per cent over the field, a screen moves pixels by
    arcminutes: the screen is left out of the ratio. Below MIN_OLD of the old map (the horizon) the new map as it is."""
    p = f'{old_cf}/{PB.deep_pb_name(scope, rob)}'
    h = fits.getheader(p)
    if PB.empirical_cell(old_cf, scope) or not h.get('MDWARP'):
        raise RuntimeError(f'{p} is not a map of the old beam with the dewarp screen of the cell - REFUSING')
    if abs(float(h.get('PBBMAJ', 0)) - float(fits.getheader(bsrc)['BMAJ'])) > 1e-6:
        raise RuntimeError(f'{p}: made for a beam of {h.get("PBBMAJ")} deg, {os.path.basename(bsrc)} has another - REFUSING')
    table, PB.EMPIRICAL_TABLE = PB.EMPIRICAL_TABLE, ''
    try:
        old, _ = PB.wideband_pb(scope, lst, bsrc, category='deep')
    finally:
        PB.EMPIRICAL_TABLE = table
    inst = np.squeeze(fits.getdata(p, memmap=False)).astype(np.float64)
    if inst.shape != old.shape:
        raise RuntimeError(f'{p}: {inst.shape} is not the grid of the library map {old.shape} - REFUSING')
    return np.where(old > MIN_OLD, inst * new / np.where(old > MIN_OLD, old, 1), new)


MIN_OLD = 0.01        # of the field center


def do_cell(root, cell, old_root=None, variants=None):
    """The beam maps and PB-corrected siblings of one cell. old_root: the root of the installed cells, only for the new version of a
    master-dewarped subband with the empirical beam (dewarped_map). variants: only these images (Stokes V, added to a cell of the
    new version whose Stokes I products stay). A cell dewarped by coadd_dewarp.py: its maps get the field that step kept."""
    from exopipe.phase3.lib.masters import coadd_dewarp as CDW
    lst, scope = cell.split('_', 1)
    cf = f'{root}/{cell}/coadd_final'
    if not os.path.isdir(cf):
        return 0, 0, []
    # ONE PB MAP PER ROBUST WEIGHTING (PB step 2, Gregg 2026-10-01 "go on step 2"): the bandwidth-smearing factor depends on
    # the image's beam, which the robust weighting sets (taper barely changes it). PB_deep_<scope>.fits keeps its meaning -
    # built with the I Taper Robust 0 master's beam, for every Robust 0 product (I Taper/NoTaper R0, V Taper R0); NEW
    # PB_deep_R075_<scope>.fits is built with the survey master's (I Taper Robust -0.75) beam for the Robust -0.75 products
    # (I Taper/NoTaper R075). The pair test is flat with the survey beam on the current catalogues (2026-10-01). A missing
    # beam source for a robust refuses that robust's siblings (never a fallback to the other map).
    maps = {}
    n_ok, n_skip, errs = 0, 0, []
    for var in variants or VARIANTS:
        src = f'{cf}/{var}_{scope}.fits'
        if not os.path.exists(src):
            continue
        try:
            a = fits.getdata(src)
            mx = float(np.nanmax(np.abs(a)))
            if not np.isfinite(mx) or mx > 1e6:
                errs.append(f'{cell} {var}: CORRUPT maxabs={mx:.3g} — skipped')
                n_skip += 1
                continue
            rob = 'R075' if var.endswith('R075') else 'R0'
            key = 'V' if PB.EMPIRICAL_TABLE and var.startswith('V_') else rob     # the empirical beam has a map of its own for V
            if key not in maps:
                bsrc = f'{cf}/I_deep_Taper_{rob}_{scope}.fits'
                if not os.path.exists(bsrc):
                    raise RuntimeError(f'no {os.path.basename(bsrc)} to take the Robust {rob} beam from - REFUSING')
                dewarped = bool(fits.getheader(bsrc).get('MDWARP'))
                kept = CDW.field_path(root, cell) if dewarped and PB.EMPIRICAL_TABLE else ''
                kept = kept if os.path.exists(kept) else ''
                if dewarped and not kept and not (old_root and PB.EMPIRICAL_TABLE and re.match(r'^\d+MHz$', scope)):
                    raise RuntimeError('master-dewarped cell: its PB maps must carry the cell\'s dewarp screen and are made '
                                       'by the dewarp install, not here - REFUSING')
                pb_map, meta = PB.wideband_pb(scope, lst, bsrc, category='deep', stokes='V' if key == 'V' else 'I')
                if kept:
                    pb_map = CDW.warp(pb_map, CDW.read_field(kept))
                elif dewarped:
                    pb_map = dewarped_map(f'{old_root}/{cell}/coadd_final', scope, lst, bsrc, rob, pb_map)
                ph = PB.pb_map_header(fits.getheader(bsrc))   # no SH* flux-scale cards, BUNIT blank (2026-11-16 ruling)
                for k in ('PBCORR',):
                    ph.pop(k, None)
                ph['PBLIBV'] = ('v1-2026-07-04', 'PB library version')
                ph['PBMETHOD'] = ('time-integrated-library', 'canonical (2026-07-11)')
                ph['PBWINDOW'] = ('60min-deep', 'PB integration window')
                ph['BEAMMOD'] = (BEAMMOD, 'beam model')
                ph['PBMODEL'] = (meta.get('pb_model', 'v1-2026-07-04'), 'factor 1: model PB library version')
                if meta.get('chromatic'):
                    ph['PBCHROM'] = (meta['chromatic'], 'factor 2: bandwidth-smearing term (a priori)')
                if meta.get('residual_pb'):
                    ph['PBRESID'] = (meta['residual_pb'], 'factor 3: measured residual gain per band')
                ph['PBROBUST'] = ('-0.75' if rob == 'R075' else '0', 'robust weighting whose beam sets factor 2')
                ph['PBBMAJ'] = (float(fits.getheader(bsrc)['BMAJ']), 'deg, beam FWHM used in factor 2')
                if PB.EMPIRICAL_TABLE:
                    ph['PBRESID'] = (meta['residual_pb'], 'beam error (x model), smearing NOT in')
                    ph['PBROBUST'] = (ph['PBROBUST'], 'robust weighting of the products it is for')
                    ph['PBBMAJ'] = (ph['PBBMAJ'], 'deg, beam FWHM of those products')
                    ph['PBSMEAR'] = (False, 'bandwidth smearing in this map (peaks only)')
                    ph['PBSTOKES'] = (meta['stokes'], 'Stokes parameter of the beam model')
                    if key != 'V':
                        pk = ph.copy()
                        pk['PBSMEAR'] = (True, 'ONLY the smearing loss of a peak, no beam')
                        pk['PBCHROM'] = (PEAK_CHROM_VERSION, 'bandwidth smearing, sine of the angle')
                        fits.writeto(f'{cf}/{PB.peak_pb_name(scope, rob)}',
                                     PB.peak_gain_map(scope, lst, bsrc, ph, pb_map.shape), pk, overwrite=True)
                fits.writeto(f'{cf}/{PB.deep_pb_name(scope, rob, "V" if key == "V" else "I")}',
                             pb_map.astype(np.float32), ph, overwrite=True)
                maps[key] = (pb_map, meta)
            pb_map, meta = maps[key]
            out = f'{cf}/{var}_pbcorr_{scope}.fits'
            PB.apply_pbcorr(src, pb_map, out, meta=meta)
            with fits.open(out, mode='update') as h:
                h[0].header['PBMETHOD'] = ('time-integrated-library',
                                           'canonical (2026-07-11); snapshot superseded')
                h[0].header['PBWINDOW'] = ('60min-deep', 'PB integration window')
                h[0].header['BEAMMOD'] = (BEAMMOD, 'beam model')
            n_ok += 1
        except Exception as e:
            errs.append(f'{cell} {var}: {e}')
    return n_ok, n_skip, errs

def main():
    MODE = _ARGV[1] if len(_ARGV) > 1 else 'all'
    tot_ok = tot_skip = 0
    all_errs = []
    cells = []
    if MODE in ('wideband', 'all'):
        cells += [(coadd_root(), c) for c in sorted(os.listdir(coadd_root()))
                  if re.match(r'^\d\dh_(Red|Green|Blue|Full)$', c)]
    if MODE in ('subband', 'all'):
        cells += [(SB_ROOT, c) for c in sorted(os.listdir(SB_ROOT))
                  if re.match(r'^\d\dh_\d+MHz$', c)]
    # P3_PBCORR_LSTS='00h,01h,...' (2026-09-07): restrict to those LST hours (parallel streams)
    _lsts = os.environ.get('P3_PBCORR_LSTS')
    if _lsts:
        _keep = set(_lsts.split(','))
        cells = [(r, c) for r, c in cells if c.split('_')[0] in _keep]
    print(f'{len(cells)} cells ({MODE}' + (f', LSTs {_lsts}' if _lsts else '') + ')', flush=True)
    for root, cell in cells:
        ok, sk, errs = do_cell(root, cell)
        tot_ok += ok; tot_skip += sk; all_errs += errs
        print(f'  {cell}: {ok} pbcorr' + (f' ({sk} corrupt-skipped)' if sk else ''),
              flush=True)
    for e in all_errs:
        print('  !!', e, flush=True)
    print(f'PBCORR-MASTERS-DONE ok={tot_ok} corrupt_skipped={tot_skip} '
          f'errors={len(all_errs) - tot_skip}', flush=True)


if __name__ == '__main__':
    main()
