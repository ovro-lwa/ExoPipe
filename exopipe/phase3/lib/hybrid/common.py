"""Helpers shared by the hybrid route's stages. Port of notaper_largescale.py (NL) at exopipe 4c7098c: log 85, rd 123,
diag_header 135, inputs_dir 144, hybrid_filter 1077, lowpass 1083, _sky_interior 1227; VARIANT / TAPER_OF 66-68 (NL md5 127: v2
uses lib/install/steps_common.md5).

Arrays are read with ordinary reads (memmap=False): never a memory map of a Lustre file, for reading or writing (Gregg 2026-11-17).
"""
import os
import time

import numpy as np

# weighting -> (co-add variant key, Phase 1 image variant, robust): R075 / R0 are the NoTaper stacks, T075 / T0 the Taper residual
# stacks of the same unit (NL 66-68)
VARIANT = {'R075': ('NoTaper_R075', 'NoTaper-Robust-0.75', -0.75), 'R0': ('NoTaper_R0', 'NoTaper-Robust-0', 0.0),
           'T075': ('Taper_R075', 'Taper-Robust-0.75', -0.75), 'T0': ('Taper_R0', 'Taper-Robust-0', 0.0)}
TAPER_OF = {'R075': 'T075', 'R0': 'T0'}
HOUR_GEN = 'lsrecon-v4-hour-images'                # a reconstruction whose large scales are those of hourly images (hour_scales.py)

_T0 = time.time()


def log(*a):
    print(f'[{time.time() - _T0:7.0f} s]', *a, flush=True)


def fft_workers():
    from exopipe.phase3.config import CFG
    return int(CFG.hybrid.FFT_WORKERS)


def rd(path):
    """The primary image as float64, squeezed to 2-D (ordinary reads)."""
    from astropy.io import fits
    return np.squeeze(fits.getdata(path, memmap=False)).astype(np.float64)


def unit_record(run_dir, unit):
    """The v2 unit record <run_dir>/_records/hybrid/<unit>.json as a dict, or None when the unit has none (not run, or inputs staged
    from production)."""
    import json
    rp = os.path.join(run_dir, '_records', 'hybrid', f'{unit}.json')
    if not os.path.exists(rp):
        return None
    with open(rp) as f:
        return json.load(f)


def diag_header(mh, what):
    """Header for an intermediate or diagnostic file: the master's WCS and beam without its product identity."""
    h = mh.copy()
    for k in ('PRODNAME', 'MSTRGEN'):
        h.remove(k, ignore_missing=True, remove_all=True)
    h['LSDIAG'] = (what[:68], 'lsrecon intermediate/diagnostic - not a product')
    return h


# THE DIFFUSE PB-MAP HEADER (Gregg 2026-11-18, Q3 of the hybrid port: "just go with your recommendations",
# R-GREGG-20261118-HYBRID-Q1-Q3-GO-WITH-RECOMMENDATIONS): a diffuse PB map (PBdiffuse_deep_<scope>.fits, hybrid split
# beam correction) starts from a reconstruction's header and carries none of the master's flux and noise cards either;
# the 456 archived maps were passed the same way on 2026-11-18 (DONE-20261118-PBDIFFUSE-MASTER-CARDS-HEADER-PASS). The
# full PB maps (PB_deep*) keep theirs. LSSTKADM (the subband stacks admitted at hybrid scales, Gregg 10-31) is a master
# card of the same kind (2026-11-19): admission is per weighting, while the diffuse map is one map for both weightings
# (the same pixels); production's maps took the card from whichever weighting's header seeded them (11 archived maps
# carry a Robust -0.75 master's value; no rebuilt map carries it).
# These live here, not in lib/masters/pb_apply.py, because pb_apply must stay production's pb_apply.py byte for byte
# (dewarp gate G-D0b; only the lines lib/dewarp/steps_common.CHILD_PERMITTED_LINE_DIFFS and the B-30 sites permit
# differ). Production's pb_apply.py has one diffuse-map rule, the PRODNAME one
# (R-GREGG-20261117-PB-PRODNAME-AND-PBDIFFUSE-SH-CARDS-GO, pb_apply.py:164-167: a map without PRODNAME, the PBdiffuse
# maps, keeps none); it has no diffuse-map MASTER-card rule (the FLUXFIT ... LSSTKADM cards below).
PBDIFFUSE_MASTER_CARDS = ('FLUXFIT', 'FLUXBND', 'FLUXABS', 'FLUXCORR', 'FLUXVER', 'FLUXBAKE', 'FLUXREF', 'IMGRMS', 'THERMNOI',
                          'LSSTKADM')
PBDIFFUSE_RULING = 'R-GREGG-20261118-HYBRID-Q1-Q3-GO-WITH-RECOMMENDATIONS'


def pbdiffuse_header(h):
    """Header h made a diffuse PB map's header, in place (also returned): pb_apply.pb_map_header, then the master's
    flux and noise cards removed with a HISTORY line."""
    from exopipe.phase3.lib.masters import pb_apply as PBA
    PBA.pb_map_header(h)
    gone = [k for k in PBDIFFUSE_MASTER_CARDS if k in h]
    for k in gone:
        del h[k]
    if gone:
        h['HISTORY'] = (f'removed {" ".join(gone)}: a diffuse primary-beam map carries no master flux or noise card '
                        f'({PBDIFFUSE_RULING})')
    return h


def pbdiffuse_header_problems(h):
    """Why a diffuse PB map's header breaks the rulings (empty list = conformant)."""
    from exopipe.phase3.lib.masters import pb_apply as PBA
    return PBA.pb_map_header_problems(h) + [f'{k} present ({PBDIFFUSE_RULING})' for k in PBDIFFUSE_MASTER_CARDS if k in h]


def inputs_dir(workdir):
    return f'{workdir}/inputs'


def write_atomic(path, data, header):
    """fits.writeto through a temporary name in the same directory and an atomic rename (production wrote in place)."""
    from astropy.io import fits
    tmp = f'{path}.part'
    fits.writeto(tmp, data, header, overwrite=True, output_verify='exception')
    from exopipe.phase3.core import placement
    placement.replace(tmp, path, drop=True)     # the product's group and ACL (core/placement.py)


def hybrid_filter(N, cdelt_deg, scale=1.0):
    """G on the rfft2 grid of an N x N image: 1 at baseline lengths below hybrid.HYB_U_IN wavelengths, a cosine to 0 at
    hybrid.HYB_U_OUT, 0 beyond; both lengths times ``scale`` (2: 1 up to HYB_U_OUT, all that the hybrid takes)."""
    from exopipe.phase3.config import CFG
    u_in, u_out = scale * float(CFG.hybrid.HYB_U_IN), scale * float(CFG.hybrid.HYB_U_OUT)
    u = np.hypot(np.fft.fftfreq(N)[:, None], np.fft.rfftfreq(N)[None, :]) / np.radians(cdelt_deg)
    return np.where(u <= u_in, 1.0, np.where(u >= u_out, 0.0, 0.5 * (1 + np.cos(np.pi * (u - u_in) / (u_out - u_in)))))


def lowpass(a, cdelt_deg, scale=1.0):
    """G (x) a, NaN taken as 0; linear (zero-padded to twice the size), so opposite horizons never mix through the FFT's
    wrap-around."""
    from scipy import fft as sfft
    w = fft_workers()
    N = a.shape[0]
    P = np.zeros((2 * N, 2 * N))
    P[:N, :N] = np.nan_to_num(a)
    return sfft.irfft2(sfft.rfft2(P, workers=w) * hybrid_filter(2 * N, cdelt_deg, scale), s=P.shape, workers=w)[:N, :N]


def sky_interior(ok, hdr):
    """ok inside 0.95 of the horizon radius (direction cosine) from the reference pixel."""
    N = ok.shape[0]
    yy, xx = np.indices((N, N))
    return ok & (np.hypot(np.radians((xx + 1 - hdr['CRPIX1']) * hdr['CDELT1']),
                          np.radians((yy + 1 - hdr['CRPIX2']) * hdr['CDELT2'])) < 0.95)
