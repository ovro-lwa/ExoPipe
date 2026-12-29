#!/usr/bin/env python
"""
pb_apply.py -- derive deep/wideband/Full PBs from the 90-map base library and apply
them to Phase-3 deep co-add masters (Stokes I).

Base library (build_pb_library.py): PB_{subband}_bin{k}.fits, 15 subbands x 6 bins,
all on a COMMON canonical sky frame (same T_REF CRVAL) so cross-band reprojection is
well defined.

Derivations:
  deep subband PB   = nanmean over the 6 bins for that subband
  band PB (R/G/B)   = inverse-variance-weighted sum of the band's 5 subband PBs
                      (same grid -> direct)
  Full PB           = inverse-variance-weighted sum over all 15 subband PBs,
                      Red/Green reprojected onto the Full (=Blue) grid
Weights = Sigma over the master's constituent nights of the per-subband `weight`
(=1/rms^2) column in that night's QA thermal_noise CSV (category=deep). Exact.

Floor: correct only where PB > 0.1 (below -> NaN).  See MOSAIC_DESIGN.md.
"""
import os
import re
import glob
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from reproject import reproject_interp

from exopipe.common import phase2_config as cfg

PB_DIR = os.environ.get("P3_PB_LIBRARY", "/lustre/pipeline/exopipe/phase3/pb_library")   # canonical library on Lustre (2026-09-08; node-local copies verified identical, never a production default)
# RESIDUAL PRIMARY BEAM (Gregg 2026-09-07): one additional multiplicative step in the PB correction of
# every master variant and residual. The library entry is a zenith-centred SIN map whose header carries the
# analytic fit (PBRF* cards); the gain is evaluated here on the TARGET grid from those coefficients, so any
# grid (1508/2358/3122 px) gets the exact same function. Achromatic (bandwidth smearing: dnu/nu x
# theta/theta_beam is frequency independent), so one entry serves every subband. Set to '' to disable
# (never in production; comparison runs only).
RESIDUAL_PB = os.environ.get('P3_RESIDUAL_PB', '/lustre/pipeline/exopipe/phase3/pb_library/residual_pb/residual_pb_v1.fits')
_RESID_CACHE = {}

# ─────────────────────────────────────────────────────────────────────────────
# THREE-FACTOR PRIMARY-BEAM CORRECTION (Gregg 2026-09-08, verbatim: "we will have the model
# PB, the correction for chromatic aberration, and a true residual. I think it's important to
# have the three separated."; landed 2026-09-09, contract step 22). PB_effective =
#   (1) MODEL PB from the library                                   -> PBMODEL
#   (2) CHROMATIC (bandwidth-smearing) term, a priori: the data are averaged over
#       CHAN_AVG_HZ = 4 x 24 kHz = 96 kHz; for a square bandpass and a Gaussian beam the
#       peak of a source at angular distance theta from the phase centre is reduced by
#       I/I0 = sqrt(pi)/(2 k) erf(k),  k = sqrt(ln 2) (dnu/nu) (theta/theta_HPBW)
#       (Bridle & Schwab, Synthesis Imaging II, eq. 18-24)              -> PBCHROM
#   (3) TRUE RESIDUAL per band, measured by Gregg's pair test with (1)x(2) applied, as a
#       gain exp(slope_b x ZA) from residual_pb_v2_perband.csv               -> PBRESID
# residual_pb_v1 (one lumped map fitted at 73 MHz) is SUPERSEDED; P3_PB_THREE_FACTOR=0
# restores it for comparison runs only, never production. A band absent from the per-band
# residual table REFUSES (no silent fallback).
# ─────────────────────────────────────────────────────────────────────────────
# ─────────────────────────────────────────────────────────────────────────────
# EMPIRICAL BEAM (Gregg 2026-12-29, R-GREGG-20261229-FLUX-SCALE-AND-PRIMARY-BEAM-REDESIGN-APPROVED items 3-5). With
# P3_PB_EMPIRICAL naming a table (band, a, b, version) the map is
#   model beam x exp(a (s - 1) + b (s^2 - 1)),  s = sine of the elevation = cosine of the angle from the field center,
# the error of the model beam fitted together with one flux number per LST hour and band to the INTEGRATED fluxes of the same
# sources in several hours (exopipe_ops/flux_beam_review_20261228/beam_fit.py). Factor (3) is replaced. Factor (2), the
# bandwidth smearing, lowers peaks and leaves integrated fluxes and surface brightness: it is NOT in the map; peak fluxes are
# divided by peak_gain_map() as well. Stokes V uses the V -> V element of the model's Mueller matrix (PB_{sb}_deep_V.fits,
# tools/build_pb_library.py --deep --stokes V). '' (default) = the three factors above, unchanged.
# ─────────────────────────────────────────────────────────────────────────────
EMPIRICAL_TABLE = os.environ.get('P3_PB_EMPIRICAL', '')
_EMPIRICAL = {}


def _empirical_table(path):
    """The rows of a table by band, read once. A band listed twice, a value that is not finite, a negative blur, a row without
    a version, or a version named 'draft' (unless P3_PB_DRAFT_OK=1: tests and trial maps) REFUSES the whole table."""
    if path in _EMPIRICAL:
        return _EMPIRICAL[path]
    if not os.path.exists(path):
        raise RuntimeError(f'empirical beam: table missing ({path!r}); REFUSING')
    import csv as _csv
    rows = {}
    with open(path) as fh:
        for r in _csv.DictReader(fh):
            band, version = r['band'], (r.get('version') or '').strip()
            if band in rows:
                raise RuntimeError(f'empirical beam: {band} listed twice in {path}; REFUSING')
            try:
                v = dict(a=float(r['a']), b=float(r['b']), blur=float(r['blur_arcmin']) / 60.0, version=version)
            except (KeyError, TypeError, ValueError) as e:
                raise RuntimeError(f'empirical beam: {band} in {path} has no number for a, b or blur_arcmin ({e!r}); REFUSING')
            if not np.all(np.isfinite([v['a'], v['b'], v['blur']])) or v['blur'] < 0 or not version:
                raise RuntimeError(f'empirical beam: {band} in {path}: values {v} not usable; REFUSING')
            if 'draft' in version.lower() and os.environ.get('P3_PB_DRAFT_OK') != '1':
                raise RuntimeError(f'empirical beam: {path} is a draft ({version}); REFUSING')
            rows[band] = v
    _EMPIRICAL[path] = rows
    return rows


def _empirical_row(band, path=None):
    path = path or EMPIRICAL_TABLE
    rows = _empirical_table(path)
    if band not in rows:
        raise RuntimeError(f'empirical beam: no row for {band} in {path}; REFUSING')
    return rows[band]


def empirical_coefficients(band, path=None):
    """(a, b, version) of a subband's beam error; a table or a band that is missing REFUSES."""
    r = _empirical_row(band, path)
    return r['a'], r['b'], r['version']


def source_blur_deg(band, path=None):
    """Extra width (FWHM, degrees) of a point source in the co-adds over the beam of the header, from the ionosphere and the
    resampling; to be added to the beam in quadrature."""
    return _empirical_row(band, path)['blur']


def same_beam(headers, what):
    """Beam maps that are averaged carry one beam: the same fitted error (PBRESID) and all with or all without the smearing
    (PBSMEAR). Anything else REFUSES."""
    s = {(str(h.get('PBRESID') or ''), h.get('PBSMEAR')) for h in headers}
    if len(s) > 1:
        raise RuntimeError(f'{what}: beam maps of different versions {sorted(map(str, s))}; REFUSING')


def empirical_gain(hdr, shape, band):
    """exp(a (s - 1) + b (s^2 - 1)) on the zenith-centered SIN grid of hdr; 1 at the field center, NaN below the horizon."""
    a, b, ver = empirical_coefficients(band)
    theta, above = _grid_theta_deg(hdr, shape)
    s = np.cos(np.radians(theta))
    g = np.exp(a * (s - 1.0) + b * (s * s - 1.0)).astype(np.float32)
    g[~above] = np.nan
    return g, ver


CHAN_AVG_HZ = float(os.environ.get('P3_CHAN_AVG_HZ', '96000'))
CHROM_VERSION = 'bs-sqbp-v1'
THREE_FACTOR = os.environ.get('P3_PB_THREE_FACTOR', '1') != '0'
RESIDUAL_V2_TABLE = os.environ.get('P3_RESIDUAL_PB_V2', '/lustre/pipeline/exopipe/phase3/pb_library/residual_pb/residual_pb_v2_perband.csv')
_CHROM_CACHE = {}


def _grid_theta_deg(hdr, shape):
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    l = np.radians((xx + 1 - hdr['CRPIX1']) * hdr['CDELT1'])
    m = np.radians((yy + 1 - hdr['CRPIX2']) * hdr['CDELT2'])
    rr = np.hypot(l, m)
    return np.degrees(np.arcsin(np.clip(rr, 0, 1))), rr <= 1.0


def chromatic_gain(hdr, shape, freq_hz, bmaj_deg, dnu_hz=None):
    """Factor (2): bandwidth-smearing peak attenuation on the zenith-centred grid of hdr for a
    subband at freq_hz imaged with beam FWHM bmaj_deg. Returns (gain float32, version)."""
    from scipy.special import erf
    dnu = CHAN_AVG_HZ if dnu_hz is None else float(dnu_hz)
    key = (shape, float(hdr['CRPIX1']), float(hdr['CRPIX2']), float(hdr['CDELT1']), float(hdr['CDELT2']),
           round(float(freq_hz)), round(float(bmaj_deg), 6), dnu)
    if key in _CHROM_CACHE:
        return _CHROM_CACHE[key]
    theta, above = _grid_theta_deg(hdr, shape)
    k = np.sqrt(np.log(2.0)) * (dnu / float(freq_hz)) * (theta / float(bmaj_deg))
    g = np.where(k > 1e-6, np.sqrt(np.pi) / (2.0 * np.maximum(k, 1e-6)) * erf(k), 1.0).astype(np.float32)
    g[~above] = np.nan
    _CHROM_CACHE[key] = (g, CHROM_VERSION)
    return g, CHROM_VERSION


def smearing_gain(hdr, shape, freq_hz, bmaj_deg, dnu_hz=None):
    """Bandwidth smearing of a peak with the SINE of the angle from the field center: in a SIN image a source moves by
    l x dnu/nu, l = sine of the angle, and the beam has the same size in l everywhere (chromatic_gain uses the angle itself)."""
    from scipy.special import erf
    dnu = CHAN_AVG_HZ if dnu_hz is None else float(dnu_hz)
    theta, above = _grid_theta_deg(hdr, shape)
    k = np.sqrt(np.log(2.0)) * (dnu / float(freq_hz)) * (np.degrees(np.sin(np.radians(theta))) / float(bmaj_deg))
    g = np.where(k > 1e-6, np.sqrt(np.pi) / (2.0 * np.maximum(k, 1e-6)) * erf(k), 1.0).astype(np.float32)
    g[~above] = np.nan
    return g


_RESID2 = None


def residual_band_slope(band):
    """Factor (3) table: per-band slope d ln g / d ZA (per degree) measured with (1)x(2) applied."""
    global _RESID2
    if _RESID2 is None:
        if not os.path.exists(RESIDUAL_V2_TABLE):
            raise RuntimeError(f'three-factor PB: per-band residual table missing ({RESIDUAL_V2_TABLE}); REFUSING')
        import csv as _csv
        _RESID2 = {r['band']: r for r in _csv.DictReader(open(RESIDUAL_V2_TABLE))}
    if band not in _RESID2:
        raise RuntimeError(f'three-factor PB: no residual row for {band} in {RESIDUAL_V2_TABLE}; REFUSING')
    return float(_RESID2[band]['slope_per_deg']), str(_RESID2[band].get('version', 'residual_pb_v2'))


def residual_band_gain(hdr, shape, band):
    theta, above = _grid_theta_deg(hdr, shape)
    s, ver = residual_band_slope(band)
    g = np.exp(s * theta).astype(np.float32)
    g[~above] = np.nan
    return g, f'{ver}:{band}'


def residual_gain(hdr, shape, path=RESIDUAL_PB):
    """g(ZA, az) of the residual primary beam on the grid described by hdr (a zenith-centred SIN header:
    CRPIX1/2, CDELT1/2). Convention verified against astropy WCS on a master: intermediate x (deg) = +RA =
    east, y = north; l = x rad, m = y rad; ZA = asin(hypot(l, m)); az = atan2(l, m) from north through east.
    Returns (gain float32 array, version string); gain is NaN below the horizon."""
    if not path:
        return None, ''
    key = (path, shape, float(hdr['CRPIX1']), float(hdr['CRPIX2']), float(hdr['CDELT1']), float(hdr['CDELT2']))
    if key in _RESID_CACHE:
        return _RESID_CACHE[key]
    h = fits.getheader(path)
    c = np.array([h[f'PBRF{k}'] for k in ('C0', 'C2', 'C4', 'A1', 'B1', 'A2', 'B2', 'A3', 'B3')], float)
    c0 = float(h['PBRNORM']); zmax = float(h['PBRZMAX']); ver = str(h['PBRESID'])
    ny, nx = shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    l = np.radians((xx + 1 - hdr['CRPIX1']) * hdr['CDELT1'])
    m = np.radians((yy + 1 - hdr['CRPIX2']) * hdr['CDELT2'])
    rr = np.hypot(l, m); above = rr <= 1.0
    zd = np.minimum(np.degrees(np.arcsin(np.clip(rr, 0, 1))), zmax); a = np.arctan2(l, m)
    g = (c[0] + c[1] * zd ** 2 + c[2] * zd ** 4 + zd * (c[3] * np.cos(a) + c[4] * np.sin(a))
         + zd ** 2 * (c[5] * np.cos(a) + c[6] * np.sin(a)) + zd ** 2 * (c[7] * np.cos(2 * a) + c[8] * np.sin(2 * a))) / c0
    g = np.clip(g, 0.5, 1.2).astype(np.float32); g[~above] = np.nan
    _RESID_CACHE[key] = (g, ver)
    return g, ver
QA_ROOT = "/lustre/pipeline/exopipe/phase2"
PB_FLOOR = 0.1


def deep_pb_name(scope, robust, stokes='I'):
    """File name of a cell's deep PB map for products of one robust weighting (PB step 2, Gregg 2026-10-01): the
    bandwidth-smearing factor uses that weighting's beam. 'R075'/'-0.75' -> PB_deep_R075_<scope>.fits (I Taper/NoTaper
    Robust -0.75: the survey master, the Stokes I search frames); 'R0'/'0' -> PB_deep_<scope>.fits (every Robust 0
    product incl. Stokes V). Anything else REFUSES. stokes='V': PB_deep_V_<scope>.fits, the Stokes V map of the empirical
    beam (a name only: which map a cell's Stokes V products are divided by is cell_pb's answer)."""
    if stokes not in ('I', 'V'):
        raise ValueError(f'unknown Stokes parameter {stokes!r}')
    if stokes == 'V':
        return f'PB_deep_V_{scope}.fits'
    r = str(robust).replace('+', '')
    if r in ('R075', '-0.75'):
        return f'PB_deep_R075_{scope}.fits'
    if r in ('R0', '0', '0.0'):
        return f'PB_deep_{scope}.fits'
    raise ValueError(f'unknown robust weighting {robust!r} for the deep PB map')


def empirical_cell(cf, scope):
    """True when the maps in a cell folder carry the empirical beam (PB_deep_<scope>.fits has PBSMEAR False). The maps decide, not
    the environment: a cell written before keeps its two maps and its Stokes V products the Robust 0 one."""
    p = f'{cf}/PB_deep_{scope}.fits'
    return os.path.exists(p) and fits.getheader(p).get('PBSMEAR') is False


def cell_pb(cf, scope, robust, stokes='I'):
    """Path of the beam map a product of the cell folder cf is divided by; the file may be missing (the caller refuses)."""
    return f"{cf}/{deep_pb_name(scope, robust, 'V' if stokes == 'V' and empirical_cell(cf, scope) else 'I')}"


def cell_pb_names(cf, scope):
    """The beam maps a cell folder must hold: one per robust weighting; with the empirical beam also the Stokes V map and the two
    maps of a peak's smearing loss."""
    names = [deep_pb_name(scope, 'R0'), deep_pb_name(scope, 'R075')]
    if empirical_cell(cf, scope):
        names += [deep_pb_name(scope, 'R0', 'V'), peak_pb_name(scope, 'R0'), peak_pb_name(scope, 'R075')]
    return names


def peak_beam(pb_path):
    """The map a PEAK flux is divided by, for the image that pb_path belongs to: a map written before the empirical beam as it is
    (the smearing is in it), a new one times the smearing loss of a peak at the same robust weighting (Stokes V: Robust 0).
    Integrated fluxes and pixels are divided by pb_path itself. A missing or different loss map REFUSES."""
    h, d = fits.getheader(pb_path), np.squeeze(fits.getdata(pb_path, memmap=False)).astype(np.float64)
    if h.get('PBSMEAR', True) is not False:
        return d
    folder, name = os.path.split(pb_path)
    p = os.path.join(folder, name.replace('PB_deep_V_', 'PB_peak_', 1).replace('PB_deep_', 'PB_peak_', 1))
    if p == pb_path or not os.path.exists(p):
        raise RuntimeError(f'{pb_path}: no map of the smearing loss of a peak beside it; REFUSING')
    ph, k = fits.getheader(p), np.squeeze(fits.getdata(p, memmap=False)).astype(np.float64)
    if ph.get('PBSMEAR') is not True or ph.get('PBRESID') != h.get('PBRESID') or k.shape != d.shape:
        raise RuntimeError(f'{p} does not belong to {name} (PBRESID {ph.get("PBRESID")!r} and {h.get("PBRESID")!r}); REFUSING')
    return d * k


def peak_pb_name(scope, robust):
    """File name of the map of the peaks' bandwidth-smearing loss (empirical beam: it is not in the PB map)."""
    return deep_pb_name(scope, robust).replace('PB_deep_', 'PB_peak_', 1)


def smearing_in_map(ph, shape, band):
    """The bandwidth-smearing factor contained in a deep PB map with header ph: 1 everywhere for a map written with PBSMEAR
    False (empirical beam), else the factor 2 of the map's own beam (PBBMAJ). map / this = the beam of the diffuse emission."""
    if ph.get('PBSMEAR', True) is False:
        return np.ones(shape, np.float32)
    return chromatic_gain(ph, shape, float(cfg.SUBBAND_FREQ_HZ[band]['center']), float(ph['PBBMAJ']))[0]


# THE PB-MAP HEADER (Gregg 2026-11-16 'go/approved', R-GREGG-20261116-PB-MAPS-SH-CARDS-REMOVE-BUNIT-BLANK-GO): a primary-beam
# map is dimensionless and carries no flux scale. A map whose header starts as a master's (phase3_pbcorr_masters) or as an
# earlier map's (phase3_master_dewarp) drops the master's SH* flux-scale cards and gets a blank BUNIT; the archived maps were
# rewritten the same way on 2026-11-16 (exopipe_ops/pb_map_header_fix_20261116.py), and the archive refuses any other PB map
# (refuse_pb_map_header).
PB_MAP_SH_CARDS = ('SHSCALE', 'SHERR', 'SHNSRC', 'SHSRCS', 'SHMETHOD', 'SHFREQ', 'SHFRQSRC', 'SHDATE')
PB_MAP_BUNIT = ('', 'dimensionless (primary-beam response)')
PB_MAP_RULING = 'R-GREGG-20261116-PB-MAPS-SH-CARDS-REMOVE-BUNIT-BLANK-GO'
# A PB map's PRODNAME is its own name, not the paired master's (Gregg 2026-11-17 'go with your recommendation.',
# R-GREGG-20261117-PB-PRODNAME-AND-PBDIFFUSE-SH-CARDS-GO): the paired master's tokens with 'shflux' dropped (no flux scale
# is applied to a beam map) and 'pbmap' added (the v2 mosaic convention). The archived maps were renamed the same way on
# 2026-11-17 (exopipe_ops/pb_map_header_fix2_20261117.py). A map without PRODNAME (the PBdiffuse maps) keeps none.
PB_MAP_PRODNAME_RULING = 'R-GREGG-20261117-PB-PRODNAME-AND-PBDIFFUSE-SH-CARDS-GO'


def pb_map_prodname(name):
    """The PB map's own product name from the paired master's PRODNAME; None if name does not parse."""
    from exopipe.phase3.core.products import build_name, parse_name
    try:
        p = parse_name(name)
    except ValueError:
        return None
    if p is None:
        return None
    if 'pbmap' in p['proc']:
        return name
    q = dict(p)
    q['proc'] = [t for t in p['proc'] if t != 'shflux'] + ['pbmap']
    return build_name(**q)


def pb_map_header(h):
    """Header h made a PB map's header, in place (also returned): the SH* cards removed, BUNIT blank, PRODNAME (when
    present) the map's own pbmap name; a HISTORY line for each change. Raises if a PRODNAME is present and does not parse."""
    gone = [k for k in PB_MAP_SH_CARDS if k in h]
    for k in gone:
        del h[k]
    h['BUNIT'] = PB_MAP_BUNIT
    if gone:
        h['HISTORY'] = (f'removed {" ".join(gone)}: a primary-beam map carries no flux scale; BUNIT blank: the map is '
                        f'dimensionless ({PB_MAP_RULING})')
    if 'PRODNAME' in h:
        old = str(h['PRODNAME'])
        new = pb_map_prodname(old)
        if new is None:
            raise RuntimeError(f'PRODNAME {old!r} does not parse; a PB map needs its own pbmap name '
                               f'({PB_MAP_PRODNAME_RULING}) - REFUSING')
        if new != old:
            h['PRODNAME'] = (new, h.comments['PRODNAME'])
            h['HISTORY'] = (f'PRODNAME set to this primary-beam map\'s own product name (token pbmap; shflux dropped); it '
                            f'was the paired master\'s name ({PB_MAP_PRODNAME_RULING})')
    return h


def pb_map_header_problems(h):
    """Why a PB map's header breaks the rulings (empty list = conformant)."""
    out = [f'{k} present' for k in PB_MAP_SH_CARDS if k in h]
    if h.get('BUNIT') != '':
        out.append(f'BUNIT {h.get("BUNIT")!r} (ruled blank)')
    if 'PRODNAME' in h and pb_map_prodname(str(h['PRODNAME'])) != str(h['PRODNAME']):
        out.append(f'PRODNAME {h["PRODNAME"]!r} is not a pbmap name ({PB_MAP_PRODNAME_RULING})')
    return out


def refuse_pb_map_header(path):
    """Raise unless the PB map at path is conformant: called before a PB map is copied into the archive."""
    bad = pb_map_header_problems(fits.getheader(path))
    if bad:
        raise RuntimeError(f'{path}: PB map header breaks {PB_MAP_RULING} ({"; ".join(bad)}) - REFUSING to archive')

_FREQ_TO_LABEL = {float(int(l[:-3])): l for l in cfg.ALL_SUBBANDS}  # 18.0 -> '18MHz'


# ----------------------------------------------------------------------
# base-library access
# ----------------------------------------------------------------------
def _bin_path(subband, k, pb_dir):
    return os.path.join(pb_dir, f"PB_{subband}_bin{k}.fits")


_DEEP_CACHE = {}          # subband -> (deep_pb, header)
_FULL_REPROJ_CACHE = {}   # subband -> deep_pb reprojected onto the Full grid


def _deep_path(subband, pb_dir):
    return os.path.join(pb_dir, f"PB_{subband}_deep.fits")


def subband_deep_v_pb(subband, pb_dir=PB_DIR):
    """Deep Stokes V beam (V -> V element of the Mueller matrix, zenith = 1) of a subband: (data, header). No fallback."""
    p = os.path.join(pb_dir, f"PB_{subband}_deep_V.fits")
    if not os.path.exists(p):
        raise RuntimeError(f'no Stokes V beam map {p}; REFUSING (the Stokes I map is not a substitute)')
    with fits.open(p) as h:
        if str(h[0].header.get('PBSTOKES', '')) != 'V':
            raise RuntimeError(f'{p}: PBSTOKES is not V; REFUSING')
        return h[0].data.astype(np.float32), h[0].header.copy()


def subband_deep_pb(subband, pb_dir=PB_DIR):
    """Deep (60-min) subband PB (data, header). Cached.

    Reads the stored 60-min map `PB_{subband}_deep.fits` (built directly over the full
    hour by build_pb_library.build_deep). Falls back to the equal-weight mean of the six
    10-min bins if the deep map is absent (numerically identical, for backward compat)."""
    if subband in _DEEP_CACHE:
        if not os.path.exists(_deep_path(subband, pb_dir)):   # a cached six-bin mean is the fallback at every use
            from exopipe.phase3.core import fallback      # WAVE2 B-30
            fallback.site('fallbacks.PB_DEEP_MAP_FALLBACK', f'{_deep_path(subband, pb_dir)} absent - the cached deep PB is '
                          f'the mean of the six 10-min bins')
        return _DEEP_CACHE[subband]
    deep_path = _deep_path(subband, pb_dir)
    if os.path.exists(deep_path):
        with fits.open(deep_path) as h:
            deep = h[0].data.astype(np.float32)
            hdr = h[0].header.copy()
    else:                                    # fallback: mean of the 6 bins
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.PB_DEEP_MAP_FALLBACK', f'{deep_path} absent - the deep PB would be the mean of the six '
                      f'10-min bins')
        stack = []
        hdr = None
        for k in range(6):
            with fits.open(_bin_path(subband, k, pb_dir)) as h:
                stack.append(h[0].data.astype(np.float32))
                if hdr is None:
                    hdr = h[0].header.copy()
        with np.errstate(invalid='ignore'):
            deep = np.nanmean(np.stack(stack, axis=0), axis=0).astype(np.float32)
    _DEEP_CACHE[subband] = (deep, hdr)
    return deep, hdr


def subband_bin_pb(subband, k, pb_dir=PB_DIR):
    with fits.open(_bin_path(subband, k, pb_dir)) as h:
        return h[0].data.astype(np.float32), h[0].header.copy()


# ----------------------------------------------------------------------
# ARBITRARY-WINDOW MODEL PB (Gregg 2026-09-23: "create a custom PB for every problematic image and divide it by
# the expected PB for that sub-LST"). The library holds the six nominal 10-minute bins; a Phase-1 10-minute image
# covers whatever window WSClean -intervals-out 6 gave it (on 29% of nights not a sidereal bin). This evaluates the
# library's OWN construction (tools/build_pb_library.py: the snapshot beam of OVRO-LWA_MROsoil_updatedheight.h5,
# sampled at sub-times through the window, below 10 deg elevation -> 0, averaged) for any window [t0, t1] in
# minutes from the start of the LST hour, on the library's pixel grid. Sub-time spacing = the library's (10/3 min),
# so the nominal window of bin k reproduces PB_{sb}_bin{k}.fits. MODEL factor only: the chromatic and residual
# factors are static functions of the pixel for a fixed phase centre and cancel in a window/bin ratio.
# ----------------------------------------------------------------------
_WIN_CACHE = {}
_BEAM_INTERP = []
_GRID_CACHE = {}
WIN_STEP_MIN = 10.0 / 3.0


def _beam_interp():
    if not _BEAM_INTERP:
        from exopipe.phase2.extractor_pb_75 import BeamModel, BEAM_PATH
        b = BeamModel(BEAM_PATH); b.load_data(); _BEAM_INTERP.append(b.interpolator)
    return _BEAM_INTERP[0]


def window_model_pb(subband, t0_min, t1_min, pb_dir=PB_DIR, quantum_min=0.5):
    """Model PB of `subband` time-averaged over minutes [t0_min, t1_min] of the LST hour (0 = hour start), on the
    library grid. Window ends are rounded to `quantum_min` for caching. Returns (map float32, header)."""
    from astropy.time import Time
    from astropy.coordinates import SkyCoord, AltAz
    import astropy.units as u
    from exopipe.common.pipeline_config import OVRO_LOC
    q0, q1 = round(t0_min / quantum_min) * quantum_min, round(t1_min / quantum_min) * quantum_min
    if q1 <= q0:
        q1 = q0 + quantum_min
    key = (subband, q0, q1)
    if key in _WIN_CACHE:
        if 'PBTREF' not in _WIN_CACHE[key][1]:        # the cached header is the library map's: no PBTREF = the default time
            from exopipe.phase3.core import fallback      # WAVE2 B-30
            fallback.site('fallbacks.PB_REFERENCE_TIME_FALLBACK', f'{subband} PB window {q0}-{q1} min: the cached window was '
                          f'computed at 2025-01-01T00:00 UTC (no PBTREF)')
        return _WIN_CACHE[key]
    _, hdr = subband_bin_pb(subband, 0, pb_dir)
    if 'PBTREF' not in hdr:                         # before the disk cache: a cached window keeps no record of its PBTREF
        from exopipe.phase3.core import fallback      # WAVE2 B-30
        fallback.site('fallbacks.PB_REFERENCE_TIME_FALLBACK', f'{subband} PB window {q0}-{q1} min: the PB header has no '
                      f'PBTREF - the beam would be computed at 2025-01-01T00:00 UTC')
    # NODE-LOCAL DISK CACHE (2026-09-23): the map depends only on (subband, window), never on the cell or night, so a
    # window is computed once per node (about 50-100 s per sub-time) and reused by every cell and worker. Re-derivable
    # scratch -> node-local /fast, never Lustre (CLAUDE.md s7). P3_PB_WINDOW_CACHE='' disables it.
    cdir = os.environ.get('P3_PB_WINDOW_CACHE', '/fast/gh/main/phase3/pb_window_cache')
    nsub = max(1, int(round((q1 - q0) / WIN_STEP_MIN)))
    cfile = f'{cdir}/{subband}_{q0:05.1f}_{q1:05.1f}_n{nsub}_{os.path.basename(os.path.dirname(os.path.abspath(pb_dir)))}.npy' if cdir else None
    if cfile and os.path.exists(cfile):
        pb = np.load(cfile)
        if pb.shape == (hdr['NAXIS2'], hdr['NAXIS1']):
            h = hdr.copy(); h['PBLSTBIN'] = (-2, 'arbitrary window (see PBWIN0/PBWIN1)')
            h['PBWIN0'] = (q0, '[min] window start from the LST hour start'); h['PBWIN1'] = (q1, '[min] window end')
            h['PBNSUB'] = (nsub, 'Sub-times averaged within this window')
            _WIN_CACHE[key] = (pb, h)
            return pb, h
    gk = (hdr['NAXIS1'], hdr['CDELT1'], hdr['CRPIX1'])
    if gk not in _GRID_CACHE:
        yy, xx = np.indices((hdr['NAXIS2'], hdr['NAXIS1']))
        ra, dec = WCS(hdr).all_pix2world(xx, yy, 0)
        _GRID_CACHE[gk] = SkyCoord(ra.ravel(), dec.ravel(), unit='deg')
    sc = _GRID_CACHE[gk]
    nsub = max(1, int(round((q1 - q0) / WIN_STEP_MIN)))
    tref = Time(hdr.get('PBTREF', '2025-01-01T00:00:00'), location=OVRO_LOC)
    freq = float(cfg.SUBBAND_FREQ_HZ[subband]['center'])
    interp = _beam_interp()
    acc = np.zeros(sc.size, np.float64)
    for j in range(nsub):
        tau_h = (q0 + (j + 0.5) * (q1 - q0) / nsub - 30.0) / 60.0      # hours from the hour midpoint
        aa = sc.transform_to(AltAz(obstime=tref + tau_h * u.hour, location=OVRO_LOC))
        el = aa.alt.deg
        resp = np.asarray(interp(np.column_stack((np.full(el.size, freq), 90.0 - el, aa.az.deg % 360.0))), np.float64)
        resp[~(el >= 10.0)] = 0.0
        acc += resp
    pb = (acc / nsub).reshape((hdr['NAXIS2'], hdr['NAXIS1'])).astype(np.float32)
    if cfile:
        os.makedirs(cdir, exist_ok=True)
        tmpf = f'{cfile}.{os.getpid()}.npy'
        np.save(tmpf, pb); os.replace(tmpf, cfile)
    h = hdr.copy(); h['PBLSTBIN'] = (-2, 'arbitrary window (see PBWIN0/PBWIN1)')
    h['PBWIN0'] = (q0, '[min] window start from the LST hour start'); h['PBWIN1'] = (q1, '[min] window end')
    h['PBNSUB'] = (nsub, 'Sub-times averaged within this window')
    _WIN_CACHE[key] = (pb, h)
    return pb, h


def window_scope_pb(scope, lst, master_path, t0_min, t1_min, pb_dir=PB_DIR, category='deep'):
    """Model PB of a subband or a wideband scope (Red/Green/Blue) over an arbitrary window, combined over the
    member subbands with the SAME inverse-variance weights wideband_pb uses. Model factor only."""
    if scope in cfg.ALL_SUBBANDS:
        return window_model_pb(scope, t0_min, t1_min, pb_dir)[0]
    if scope == 'Full':
        raise RuntimeError('window_scope_pb: Full is not supported (cross-grid); REFUSING')
    weights, _u, _m = subband_weights(lst, constituent_dates(master_path), category=category)
    acc, ws = None, 0.0
    for sb in cfg.SUBBAND_BANDS[scope]:
        w = weights.get(sb, 0.0)
        if w <= 0:
            continue
        m = window_model_pb(sb, t0_min, t1_min, pb_dir)[0]
        acc = np.zeros(m.shape, np.float64) if acc is None else acc
        acc += w * np.nan_to_num(m, nan=0.0); ws += w
    if acc is None:
        raise RuntimeError(f'window_scope_pb: no weighted member of {scope} for {lst}; REFUSING')
    return (acc / ws).astype(np.float32)


# ----------------------------------------------------------------------
# weights from constituent-night QA CSVs
# ----------------------------------------------------------------------
def constituent_dates(master_path):
    """Parse 'COADD constituent YYYY-MM-DD' HISTORY lines from a master."""
    hdr = fits.getheader(master_path)
    hist = "\n".join(str(c) for c in hdr.get('HISTORY', []))
    return sorted(set(re.findall(r'constituent\s+(20\d\d-\d\d-\d\d)', hist)))


def _find_qa_csv(lst, date):
    pat = os.path.join(QA_ROOT, lst, date, 'Science_*', 'QA',
                       f'{date}_{lst}_thermal_noise.csv')
    hits = sorted(glob.glob(pat))
    return hits[-1] if hits else None


def subband_weights(lst, dates, category='deep'):
    """Sum per-subband inverse-variance weight over constituent nights.

    Returns (weights: dict label->float, used_dates, missing_dates).
    """
    import csv
    weights = {l: 0.0 for l in cfg.ALL_SUBBANDS}
    used, missing = [], []
    for date in dates:
        p = _find_qa_csv(lst, date)
        if not p:
            missing.append(date)
            continue
        used.append(date)
        with open(p) as f:
            for row in csv.DictReader(f):
                if row.get('category') != category:
                    continue
                label = _FREQ_TO_LABEL.get(float(row['freq']))
                w = float(row['weight'])
                if label and np.isfinite(w):
                    weights[label] += w
    return weights, used, missing


# ----------------------------------------------------------------------
# wideband / Full PB assembly
# ----------------------------------------------------------------------
def _canonical_full_wcs(pb_dir=PB_DIR):
    """Target WCS for the Full/Blue grid (3122^2, canonical CRVAL)."""
    _, hdr = subband_bin_pb('73MHz', 0, pb_dir)   # a Blue subband = Full geometry
    return WCS(hdr), hdr


def wideband_pb(scope, lst, master_path, pb_dir=PB_DIR, category='deep', binidx=None, stokes='I'):
    """Effective PB for scope in {'Red','Green','Blue','Full', or a subband label}.

    binidx=None -> deep (mean of bins); binidx=k -> that 10-min sub-LST bin.
    stokes='V' (empirical beam, deep only) -> the Stokes V beam.
    Returns (pb_map, meta) where meta records weights/dates used.
    """
    if stokes not in ('I', 'V'):
        raise ValueError(f'unknown Stokes parameter {stokes!r}')
    if stokes == 'V' and (not EMPIRICAL_TABLE or binidx is not None):
        raise RuntimeError('a Stokes V beam exists for the hour only and with the empirical beam only; REFUSING')
    dates = constituent_dates(master_path)
    weights, used, missing = subband_weights(lst, dates, category=category)

    if scope in cfg.ALL_SUBBANDS:
        members = [scope]
    elif scope == 'Full':
        members = list(cfg.ALL_SUBBANDS)
    else:
        members = list(cfg.SUBBAND_BANDS[scope])

    def _pb_of(sb):
        if stokes == 'V':
            return subband_deep_v_pb(sb, pb_dir)
        return (subband_deep_pb(sb, pb_dir) if binidx is None
                else subband_bin_pb(sb, binidx, pb_dir))

    _emp_ver = set()

    def _emp(grid, ghdr, sb):              # the measured beam error of the member itself, before the members are averaged
        if not EMPIRICAL_TABLE:
            return grid
        g, v = empirical_gain(ghdr, grid.shape, sb)
        _emp_ver.add(v)
        return grid * g

    if scope == 'Full':
        # combine on the Full (=Blue) grid; reproject Red/Green up.
        tgt_wcs, tgt_hdr = _canonical_full_wcs(pb_dir)
        shape = (tgt_hdr['NAXIS2'], tgt_hdr['NAXIS1'])
        acc = np.zeros(shape, np.float64)
        wsum = 0.0
        for sb in members:
            w = weights.get(sb, 0.0)
            if w <= 0:
                continue
            if binidx is None and stokes == 'I' and sb in _FULL_REPROJ_CACHE:
                if not os.path.exists(_deep_path(sb, pb_dir)):
                    from exopipe.phase3.core import fallback      # WAVE2 B-30
                    fallback.site('fallbacks.PB_DEEP_MAP_FALLBACK', f'{_deep_path(sb, pb_dir)} absent - the cached Full-grid '
                                  f'PB of {sb} is the mean of the six 10-min bins')
                grid = _FULL_REPROJ_CACHE[sb]
            else:
                data, hdr = _pb_of(sb)
                if (hdr['NAXIS1'], hdr['NAXIS2']) == (tgt_hdr['NAXIS1'], tgt_hdr['NAXIS2']):
                    grid = data
                else:
                    grid, _ = reproject_interp((data, WCS(hdr)), tgt_wcs,
                                               shape_out=shape, order='bilinear')
                if binidx is None and stokes == 'I':
                    _FULL_REPROJ_CACHE[sb] = grid
            acc += w * np.nan_to_num(_emp(grid, tgt_hdr, sb), nan=0.0)
            wsum += w
        if not wsum > 0:
            from exopipe.phase3.core import fallback      # WAVE2 B-30
            fallback.site('fallbacks.PB_WEIGHTS_FALLBACK', f'{lst} {scope}: no member subband with a positive weight - the '
                          f'PB would be the unnormalized sum (zeros)')
        pb = (acc / wsum).astype(np.float32) if wsum > 0 else acc.astype(np.float32)
    else:
        # single grid (subband or one band) -> direct weighted sum
        acc, wsum, ref = None, 0.0, None
        for sb in members:
            w = weights.get(sb, 0.0)
            if w <= 0:
                continue
            data, hdr = _pb_of(sb)
            if acc is None:
                acc = np.zeros_like(data, np.float64)
                ref = hdr
            acc += w * np.nan_to_num(_emp(data, hdr, sb), nan=0.0)
            wsum += w
        pb = (acc / wsum).astype(np.float32) if (acc is not None and wsum > 0) else None

    meta = dict(scope=scope, lst=lst, cadence=('deep' if binidx is None else f'bin{binidx}'),
                n_dates=len(used), n_missing=len(missing), members=members,
                weights={k: weights[k] for k in members},
                used_dates=used, missing_dates=missing, residual_pb='', chromatic='', pb_model='v1-2026-07-04')
    if pb is not None and EMPIRICAL_TABLE:
        if len(_emp_ver) > 1:
            raise RuntimeError(f'empirical beam: members of {scope} carry different versions {sorted(_emp_ver)}; REFUSING')
        meta['residual_pb'] = next(iter(_emp_ver), '')
        meta['stokes'] = stokes
    elif pb is not None and THREE_FACTOR:
        # factors (2) and (3), weighted over the member subbands exactly as the model PB is
        _ghdr = tgt_hdr if scope == 'Full' else ref
        try:
            _mh = fits.getheader(master_path)
            _bmaj = float(_mh['BMAJ']); _nu0 = float(_mh.get('RESTFRQ') or 0.0)
        except Exception as _e:
            raise RuntimeError(f'three-factor PB: master beam/RESTFRQ unreadable for {master_path}: {_e}; REFUSING')
        if not _nu0 > 0:
            from exopipe.phase3.core import fallback      # WAVE2 B-30
            fallback.site('fallbacks.PB_RESTFRQ_FALLBACK', f'{master_path}: no RESTFRQ - the member beams of {scope} would '
                          f'not be scaled as 1/nu in factor 2')
        _acc = np.zeros(pb.shape, np.float64); _racc = np.zeros(pb.shape, np.float64); _ws = 0.0
        for sb in members:
            w = weights.get(sb, 0.0)
            if w <= 0:
                continue
            _nu = float(cfg.SUBBAND_FREQ_HZ[sb]['center'])
            _bm = _bmaj * (_nu0 / _nu) if _nu0 > 0 else _bmaj      # beam scales as 1/nu across a band's members
            _c, _cv = chromatic_gain(_ghdr, pb.shape, _nu, _bm)
            _r, _rv = residual_band_gain(_ghdr, pb.shape, sb)
            _acc += w * np.nan_to_num(_c, nan=1.0); _racc += w * np.nan_to_num(_r, nan=1.0); _ws += w
        if _ws > 0:
            pb = (pb * (_acc / _ws) * (_racc / _ws)).astype(np.float32)
            meta['chromatic'] = CHROM_VERSION
            meta['residual_pb'] = 'residual_pb_v2-perband'
    elif pb is not None and RESIDUAL_PB:
        # SUPERSEDED single lumped step (residual_pb_v1); comparison runs only
        _ghdr = tgt_hdr if scope == 'Full' else ref
        g, ver = residual_gain(_ghdr, pb.shape)
        if g is not None:
            pb = (pb * np.where(np.isfinite(g), g, 1.0)).astype(np.float32)
            meta['residual_pb'] = ver
    return pb, meta


def peak_gain_map(scope, lst, master_path, hdr, shape, category='deep'):
    """Loss of a PEAK by bandwidth smearing on the grid of hdr (empirical beam only): the members' smearing_gain averaged with
    the weights of wideband_pb; the beam of the master scales as 1/frequency over a band's members, and the real size of a
    source in the co-add (source_blur_deg) is added to it: a broader source loses less. Peak flux = pixel /
    beam map / this map; integrated fluxes and surface brightness do not use it. It does not depend on the time, only on the
    beam of the image: for a 10-minute image give that image (or its master) as master_path."""
    mh = fits.getheader(master_path)
    bmaj, nu0 = float(mh['BMAJ']), float(mh.get('RESTFRQ') or 0.0)
    if not nu0 > 0:
        raise RuntimeError(f'{master_path}: no RESTFRQ, the beams of the members are unknown; REFUSING')
    members = ([scope] if scope in cfg.ALL_SUBBANDS else list(cfg.ALL_SUBBANDS) if scope == 'Full'
               else list(cfg.SUBBAND_BANDS[scope]))
    weights, _u, _m = subband_weights(lst, constituent_dates(master_path), category=category)
    acc, ws = np.zeros(shape, np.float64), 0.0
    for sb in members:
        w = weights.get(sb, 0.0)
        if w > 0:
            nu = float(cfg.SUBBAND_FREQ_HZ[sb]['center'])
            acc += w * smearing_gain(hdr, shape, nu, float(np.hypot(bmaj * nu0 / nu, source_blur_deg(sb))))
            ws += w
    if not ws > 0:
        raise RuntimeError(f'{lst} {scope}: no member subband with a positive weight; REFUSING')
    return (acc / ws).astype(np.float32)


# ----------------------------------------------------------------------
# apply
# ----------------------------------------------------------------------
def sibling_check(sib_path, plain_path, pb_map):
    """CONTENT test of a pbcorr sibling against a PB map (Gregg 2026-10-03, preamble approved): sibling x PB == plain
    (relative 1e-5) wherever PB > the sibling's own PBFLOOR and the plain is finite, NaN everywhere else. Returns (ok, reason).
    The existence of a sibling is never evidence that it matches the cell's current PB map."""
    s = np.squeeze(fits.getdata(sib_path)).astype(np.float64); p = np.squeeze(fits.getdata(plain_path)).astype(np.float64)
    b = np.asarray(pb_map, dtype=np.float64)
    if not (s.shape == p.shape == b.shape):
        return False, f'shapes {s.shape} {p.shape} {b.shape}'
    floor = float(fits.getheader(sib_path).get('PBFLOOR', PB_FLOOR))
    # a PB value AT the floor within float32 precision (float32 0.1 = 0.10000000149) is above it in float64 and not above it
    # in float32: either blank or filled is correct there, so those pixels are tested by neither condition (measured
    # 2026-10-03: one such pixel each in 02h 73MHz, 14h/16h/20h Blue)
    tie = np.isfinite(b) & (np.abs(b - floor) <= 1e-6 * max(floor, 1.0))
    v = np.isfinite(b) & (b > floor) & np.isfinite(p) & ~tie
    n_out = int(np.isfinite(s[~v & ~tie]).sum())
    if n_out:
        return False, f'{n_out} finite pixels where PB <= {floor} or the plain is blank'
    d = np.abs(s[v] * b[v] - p[v]); bad = int((~(d <= 1e-5 * np.abs(p[v]) + 1e-9)).sum())
    return (bad == 0, f'sibling x PB == plain at {int(v.sum())} pixels' if bad == 0 else f'{bad} of {int(v.sum())} pixels differ')


def apply_pbcorr(master_path, pb_map, out_path, floor=PB_FLOOR, meta=None):
    """Divide master by pb_map where pb>floor (else NaN); write _pbcorr.fits."""
    with fits.open(master_path) as h:
        data = h[0].data.astype(np.float32)
        hdr = h[0].header.copy()
    img = data.squeeze()
    if img.shape != pb_map.shape:
        raise ValueError(f"shape mismatch {img.shape} vs PB {pb_map.shape}")
    valid = np.isfinite(pb_map) & (pb_map > floor)
    out = np.full_like(img, np.nan)
    out[valid] = img[valid] / pb_map[valid]
    hdr['PBCORR'] = (True, 'OVRO-LWA PB library correction applied')
    # the sibling must NOT inherit the master's PRODNAME (archive name collision): drop it; the
    # header-standard pass rebuilds it from the file name with the pbcorr token (2026-09-09)
    if 'PRODNAME' in hdr:
        _pn = str(hdr['PRODNAME'])
        hdr['PRODNAME'] = (_pn.replace('_dewarped_', '_pbcorr_dewarped_', 1) if '_dewarped_' in _pn and '_pbcorr_' not in _pn else _pn,
                           'Phase 3 product name (grammar; pbcorr sibling)')
    hdr['PBFLOOR'] = (floor, 'PB floor below which pixels set NaN')
    hdr['PBLIBV'] = ('v1-2026-07-04', 'PB library version')
    hdr['PBMODEL'] = ((meta or {}).get('pb_model', 'v1-2026-07-04'), 'factor 1: model PB library version')
    if meta and meta.get('chromatic'):
        hdr['PBCHROM'] = (meta['chromatic'], f'factor 2: bandwidth smearing, {CHAN_AVG_HZ:.0f} Hz channels')
    if meta and meta.get('residual_pb'):
        hdr['PBRESID'] = (meta['residual_pb'], 'factor 3: measured residual gain (x model x chromatic)' if meta.get('chromatic')
                          else 'beam error (x model), smearing NOT in')
    if meta and meta.get('stokes'):
        hdr['PBSTOKES'] = (meta['stokes'], 'Stokes parameter of the beam model')
    if meta:
        hdr['PBNDATE'] = (meta.get('n_dates', -1), 'Constituent nights with QA weights')
        if meta.get('n_missing'):
            hdr['PBMISS'] = (meta['n_missing'], 'Constituent nights missing QA CSV')
    fits.writeto(out_path, out.astype(np.float32), hdr, overwrite=True)
    return out_path
