"""Astrometry - the position-uncertainty model and the geometry every tier shares (PHASE3_ARCHITECTURE.md section 5).

Every position and association in Phase 3 flows through this module (CLAUDE.md 6); numpy is imported inside the
functions that need it (the module stays light for the processes that import it for one helper). Moved here from
exopipe_ops/p3s3_astrom.py (the production deep model) and the elevation helpers that were re-implemented in a dozen
places with four different observatory latitudes; the ONE observatory location is common/pipeline_config.OVRO_LOC.

Model (COADD_ASTROMETRIC_ERROR.md 2026-07-07/08, ratified):
- systematic, 1 sigma per axis: by band class and elevation bin (``CFG.astrometry.SYS_ARCMIN``), times the class
  scale ``CFG.astrometry.SYS_SCALE`` (e.g. Stokes V Red class x1.5);
- statistical: ``CFG.astrometry.STAT_COEFF`` (0.42) x beam FWHM / S/N (S3b);
- combined in quadrature per axis; the offset percentile is the Rayleigh CDF of a separation at that sigma.
Subbands map to the band class of their frequency (Red 18-36, Green 41-59, Blue 64-82 MHz; Gregg 2026-10-07 Q14);
Full uses the Green figures.
"""
import math


def _cfg():
    from exopipe.phase3.config import CFG
    return CFG


def observatory_lat_deg():
    from exopipe.common.pipeline_config import OVRO_LOC
    return float(OVRO_LOC.lat.deg)


def band_class(band):
    if band in ('Red', 'Green', 'Blue'):
        return band
    if band == 'Full':
        return 'Green'
    try:
        f = int(str(band).replace('MHz', ''))
    except ValueError:
        return 'Green'
    return 'Red' if f <= 36 else ('Green' if f <= 59 else 'Blue')


def sys_arcmin(band, elevation_deg):
    """Per-axis systematic scatter (arcmin) of the deep model at an elevation (deg); None = zenith."""
    cls = band_class(band)
    el = 90.0 if elevation_deg is None else float(elevation_deg)
    table = _cfg().astrometry.SYS_ARCMIN
    for (lo, hi), v in table.items():
        if lo <= el <= hi:
            return v[cls]
    return table[min(table)][cls]


def sys_scale(stokes, band):
    """Class scale of the systematic (build_source_catalogs_v3._sys_det: Stokes V Red-class bands x1.5)."""
    cls = 'Full' if band == 'Full' else band_class(band)
    return float(_cfg().astrometry.SYS_SCALE.get((stokes, cls), 1.0))


def stat_arcmin(beam_fwhm_arcmin, snr):
    return _cfg().astrometry.STAT_COEFF * float(beam_fwhm_arcmin) / max(abs(float(snr)), 1.0)


def sigma_arcmin(band, elevation_deg, beam_fwhm_arcmin, snr):
    return math.hypot(sys_arcmin(band, elevation_deg), stat_arcmin(beam_fwhm_arcmin, snr))


def offset_pct(sep_arcmin, band, elevation_deg, beam_fwhm_arcmin, snr):
    """Rayleigh percentile (0-100) of a separation given the per-axis sigma."""
    s = max(sigma_arcmin(band, elevation_deg, beam_fwhm_arcmin, snr), 1e-3)
    return 100.0 * (1.0 - math.exp(-0.5 * (float(sep_arcmin) / s) ** 2))


def elevation_formula_deg(ra_deg, dec_deg, lst_deg):
    """LEGACY: the spherical formula's elevation (deg) of (ra, dec) taken as of date at local sidereal angle lst_deg, at the
    observatory latitude (no precession, nutation, aberration or refraction: up to ~0.3 deg from the exact elevation). Only
    for quantities a recorded input was derived with (the table elevation band key, the table-noise harvest cut, the
    snapshot search's domain mask; the exact-elevation pull request, 2026-12-19): tests/test_elevation_exact.py lists the
    sites allowed to call it. Every elevation FLOOR uses elevation_exact_deg."""
    ha = math.radians(lst_deg - ra_deg)
    d = math.radians(dec_deg)
    lat = math.radians(observatory_lat_deg())
    return math.degrees(math.asin(math.sin(d) * math.sin(lat) + math.cos(d) * math.cos(lat) * math.cos(ha)))


_EXACT_LOC = []
_PIPELINE_CONFIG = []
_IERS_CONFIG = []
_IERS = []          # [(table, path, (first MJD, last MJD))]: the pinned Earth-orientation table, loaded once per process


def _common_module(name, cache):
    """common/<name> - from the package, or, in a standalone load of this file (the snapshot view's Python 3.6 child loads it
    without the exopipe package: lib/catalog/deep_omission.astrometry), from that file beside it."""
    if not cache:
        try:
            import importlib
            m = importlib.import_module(f'exopipe.common.{name}')
        except ImportError:
            import importlib.util
            import os
            p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'common', f'{name}.py')
            spec = importlib.util.spec_from_file_location(f'exopipe3_{name}_standalone', p)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
        cache.append(m)
    return cache[0]


def _pipeline_config():
    """common/pipeline_config (the package's, or the file's in a standalone load)."""
    return _common_module('pipeline_config', _PIPELINE_CONFIG)


def _iers_config():
    """common/iers_config: the pinned IERS table's file and sha256 (the package's, or the file's in a standalone load)."""
    return _common_module('iers_config', _IERS_CONFIG)


def _ovro_loc():
    """common/pipeline_config.OVRO_LOC (the package's, or the file's in a standalone load)."""
    return _pipeline_config().OVRO_LOC


LEAP_FREE_FROM_MJD = 57754.0    # 2017-01-01: no leap second after the one of 2016-12-31 (iers_table refuses a table with one)


class IERSCoverageError(ValueError):
    """A time the pinned Earth-orientation table does not cover (iers_table): the exact elevation refuses it."""


def iers_table():
    """(table, path, (first MJD, last MJD)) of the exact elevation's Earth orientation: the IERS-A table
    common/iers_config.IERS_TABLE_FILE (beside that file; UT1-UTC and polar motion, its predictions included), read once
    per process and never downloaded. A file whose sha256 is not IERS_TABLE_SHA256 REFUSES (ValueError). The coverage is the
    span of rows with UT1-UTC and both polar-motion values."""
    if not _IERS:
        import hashlib
        import os
        import numpy as np
        from astropy.utils import iers
        cfg = _iers_config()
        path = os.path.join(os.path.dirname(os.path.abspath(cfg.__file__)), cfg.IERS_TABLE_FILE)
        with open(path, 'rb') as fh:
            sha = hashlib.sha256(fh.read()).hexdigest()
        if sha != cfg.IERS_TABLE_SHA256:
            raise ValueError(f'IERS table {path}: sha256 {sha} is not iers_config.IERS_TABLE_SHA256 '
                             f'{cfg.IERS_TABLE_SHA256} - REFUSING')
        tab = iers.IERS_A.open(file=path)
        mjd = np.asarray(getattr(tab['MJD'], 'value', tab['MJD']), float)
        good = np.ones(len(mjd), bool)
        for c in ('UT1_UTC', 'PM_x', 'PM_y'):
            good &= ~np.ma.getmaskarray(tab[c]) & np.isfinite(np.asarray(getattr(tab[c], 'value', tab[c]), float))
        if not good.any():
            raise ValueError(f'IERS table {path}: no row with UT1-UTC and polar motion - REFUSING')
        ut = np.asarray(getattr(tab['UT1_UTC'], 'value', tab['UT1_UTC']), float)[good]
        step = np.flatnonzero((np.abs(np.diff(ut)) > 0.5) & (mjd[good][1:] > LEAP_FREE_FROM_MJD))
        if step.size:
            raise ValueError(f'IERS table {path}: a leap second (UT1-UTC step) at MJD {mjd[good][1:][step[0]]:.0f}, after the '
                             f'last one of 2016-12-31 - the call\'s "dubious year" filter assumes none: REFUSING')
        _IERS.append((tab, path, (float(mjd[good].min()), float(mjd[good].max()))))
    return _IERS[0]


def elevation_exact_deg(ra_deg, dec_deg, t_utc):
    """Exact elevation (deg, numpy array) of ICRS (J2000) positions, each at its own UTC instant: astropy AltAz at the ONE
    observatory location (common/pipeline_config.OVRO_LOC), pressure 0 (geometric, no refraction), with UT1-UTC and polar
    motion from the pinned IERS-A table (iers_table: common/iers_config.IERS_TABLE_FILE, the table the snapshot chat's
    production judged with). ``t_utc``: astropy Time (utc) or unix seconds, one for all or one per position. One AltAz frame
    per distinct instant, vectorized over that instant's positions (a cell holds a few hundred instants); NaN where a position
    or a time is not finite. A finite time outside the table's coverage (its predictions included; from its first row's
    instant to before its last row's - at the last row astropy already falls back) REFUSES (IERSCoverageError, naming the
    time and the table). The table is set for this call only (iers.earth_orientation_table),
    with iers.conf.auto_download off for the call only: nothing is downloaded and no IERS warning is raised, and the rest of
    the process keeps astropy's default table (removal_rules.frame_mid_lst_deg). Leaving UT1-UTC and polar motion out (the
    bundled IERS-B table ends 2023-01-15: UT1-UTC 0 s and the mean pole after it) moves an elevation by up to 3.7e-4 deg
    (13,374 positions above the horizon, 2024-12-01 to 2026-12-19; measured 2026-12-19). ERFA's "dubious year" warning (the
    interpreter's leap-second horizon, not the table) is filtered for the call: no leap second follows 2016-12-31 (iers_table
    refuses a table with one). Mirrors clv15 phase3_snapshot_astro.elevation_exact_deg (the snapshot tier's exact
    elevation, on astropy's default table, which on the nodes is this file)."""
    import numpy as np
    from astropy.time import Time
    from astropy.coordinates import SkyCoord, AltAz
    from astropy.utils import iers
    import astropy.units as u
    ra = np.atleast_1d(np.asarray(ra_deg, float))
    dec = np.atleast_1d(np.asarray(dec_deg, float))
    if isinstance(t_utc, Time):
        t_utc = t_utc.utc.unix
    t = np.broadcast_to(np.atleast_1d(np.asarray(t_utc, float)), ra.shape)
    out = np.full(ra.shape, np.nan)
    ok = np.isfinite(ra) & np.isfinite(dec) & np.isfinite(t)
    if not ok.any():
        return out
    if not _EXACT_LOC:
        _EXACT_LOC.append(_ovro_loc())
    tab, path, (lo, hi) = iers_table()
    tu, inv = np.unique(t[ok], return_inverse=True)
    mjd = 40587.0 + tu / 86400.0
    # the last row itself is outside: astropy interpolates between a row and the NEXT one (searchsorted side='right'), so at
    # exactly the last row's MJD it reports TIME_BEYOND_IERS_RANGE and falls back (the mean pole, degraded UT1-UTC)
    off = (mjd < lo) | (mjd >= hi)
    if off.any():
        raise IERSCoverageError(f'exact elevation: {Time(tu[off][0], format="unix", scale="utc").isot} UTC (and '
                                f'{int(off.sum()) - 1} other instant(s)) is outside the IERS table {path} (UT1-UTC and polar '
                                f'motion, predictions included: {Time(lo, format="mjd").iso[:10]} to '
                                f'{Time(hi, format="mjd").iso[:10]}) - REFUSING; a newer table is a config change '
                                f'(iers_config.IERS_TABLE_FILE / IERS_TABLE_SHA256)')
    idx = np.flatnonzero(ok)
    order = np.argsort(inv, kind='stable')
    bounds = np.searchsorted(inv[order], np.arange(len(tu) + 1))
    import warnings
    with iers.earth_orientation_table.set(tab), iers.conf.set_temp('auto_download', False), warnings.catch_warnings():
        # ERFA's "dubious year": the interpreter's leap-second table ends ~5 years after its ERFA release (astropy 4.1 of the
        # Python 3.6 children: 2024); there is no leap second after 2016-12-31 in the pinned table (iers_table), so TAI - UTC
        # is 37 s throughout and the warning says nothing about the result
        warnings.filterwarnings('ignore', message='.*dubious year')
        # astropy's note on its own leap-second file, for the same reason (seen where no newer file is in the user's cache)
        warnings.filterwarnings('ignore', message='leap-second file is expired')
        for k in range(len(tu)):
            sel = idx[order[bounds[k]:bounds[k + 1]]]
            sc = SkyCoord(ra=ra[sel] * u.deg, dec=dec[sel] * u.deg, frame='icrs')
            out[sel] = sc.transform_to(AltAz(obstime=Time(tu[k], format='unix', scale='utc'), location=_EXACT_LOC[0],
                                             pressure=0 * u.hPa)).alt.deg
    return out


def frame_mid_utc(date_obs, date_end):
    """The mid-time (astropy Time, utc) of a frame or a window stack: (DATE-OBS + DATE-END) / 2. Refuses (ValueError) when
    either is missing or unreadable, or the end precedes the start: an elevation floor never falls back to a nominal LST."""
    from astropy.time import Time
    if not date_obs or not date_end:
        raise ValueError(f'frame mid-time: DATE-OBS {date_obs!r} / DATE-END {date_end!r} missing')
    a, b = Time(str(date_obs).strip(), scale='utc'), Time(str(date_end).strip(), scale='utc')
    if b < a:
        raise ValueError(f'frame mid-time: DATE-END {date_end} precedes DATE-OBS {date_obs}')
    return a + (b - a) / 2


def snapshot_time_unix(tier, instant_mid_unix, ts):
    """The instant (unix s) a snapshot row's elevation is judged at: '10s' its record's instant_mid_unix (never the file-name
    ts, which differs by -917 to +911 s); '1min' its block ts + 30 s (never the first member's instant, -51.6 to +71.4 s
    from ts). Refuses (ValueError) an unknown tier or a missing time."""
    import math as _m
    if tier == '10s':
        v = instant_mid_unix
    elif tier == '1min':
        v = None if ts is None else float(ts) + 30.0
    else:
        raise ValueError(f'snapshot tier {tier!r}: 10s or 1min')
    try:
        v = float(v)
    except (TypeError, ValueError):
        raise ValueError(f'snapshot {tier} row without a time ({instant_mid_unix!r}, ts {ts!r})')
    if not _m.isfinite(v):
        raise ValueError(f'snapshot {tier} row without a finite time ({v})')
    return v


def snapshot_times_unix(tiers, instant_mid_unix, ts):
    """snapshot_time_unix over arrays (a batch's detection record): the instant (unix s) of each row - '1min' ts + 30 s, '10s'
    instant_mid_unix. Refuses (ValueError) a tier other than 10s / 1min or a row without a finite time."""
    import numpy as np
    t = np.asarray(tiers)
    im, tsu = np.asarray(instant_mid_unix, float), np.asarray(ts, float)
    bad = ~np.isin(t, ('10s', '1min'))
    if bad.any():
        raise ValueError(f'snapshot tiers {sorted(set(t[bad].tolist()))[:3]}: 10s or 1min')
    out = np.where(t == '1min', tsu + 30.0, im)
    if not np.isfinite(out).all():
        raise ValueError(f'{int((~np.isfinite(out)).sum())} snapshot rows without a finite time')
    return out


def sep_arcmin(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(math.radians, (ra1, dec1, ra2, dec2))
    c = math.sin(d1) * math.sin(d2) + math.cos(d1) * math.cos(d2) * math.cos(r1 - r2)
    return math.degrees(math.acos(max(-1.0, min(1.0, c)))) * 60.0


# ---------------------------------------------------------------------------------------------------------------------
# association quantities of a Mahalanobis offset (the cross-Stokes link, lib/catalog/stokes_link.py;
# R-GREGG-20261124-CROSS-STOKES-LINK-TEST-APPROVED): the offset percentile and the chance-coincidence probability that
# CLAUDE.md asks of every association ("no hard association radius; record the offset percentile and the
# chance-coincidence probability, and mark ambiguous associations as ambiguous")
# ---------------------------------------------------------------------------------------------------------------------

def offset_pct_profile(u, prof):
    """Offset percentile (0-100) of a Mahalanobis offset u (in sigma of the pair's combined covariance) under a radial
    offset profile prof = (t, s1, s2, nu): weight 1 - t of a 2-D Gaussian of scale s1 and weight t of a 2-D Student t of
    scale s2 and nu degrees of freedom (design B's PROFILE_WS, config catalog_grouping). Closed form of the profile's
    cumulative mass within u (grouping._profile_mass integrates the same density numerically)."""
    t, s1, s2, nu = (float(x) for x in prof)
    q = float(u) ** 2
    return 100.0 * ((1.0 - t) * (1.0 - math.exp(-q / (2.0 * s1 * s1))) + t * (1.0 - (1.0 + q / (nu * s2 * s2)) ** (-nu / 2.0)))


def p_chance_ellipse(rho_per_arcsec2, u, det_cov_arcsec4):
    """Chance-coincidence probability (0-1) of an association at Mahalanobis offset u: the probability that at least one
    unrelated source of areal density rho (per arcsec^2) falls inside the error ellipse out to u, whose area is
    pi u^2 sqrt(det S) arcsec^2 for the pair's combined covariance S (det in arcsec^4); Poisson: 1 - exp(-rho x area)."""
    area = math.pi * float(u) ** 2 * math.sqrt(max(float(det_cov_arcsec4), 0.0))
    return 1.0 - math.exp(-float(rho_per_arcsec2) * area)


# ---------------------------------------------------------------------------------------------------------------------
# identity-level association (the cross-Stokes link, lib/catalog/stokes_link.py; R-GREGG-20261124-CROSS-STOKES-LINK-TEST-
# APPROVED): the mean position and covariance of a group of detections, and design B's association test between two such
# means. The arithmetic is design B's (lib/catalog/grouping.py offset_en, _inv2, _quad, _areal, mean_position), line for line,
# so the link's numbers are those of the grouping's identity level.
# ---------------------------------------------------------------------------------------------------------------------

def tangent_offset_arcsec(ra1, de1, ra2, de2):
    """(east, north) offset (arcsec) of position 2 from position 1, in 1's tangent plane (arrays; degrees in)"""
    import numpy as np
    a1, d1, a2, d2 = map(np.radians, (ra1, de1, ra2, de2))
    cosc = np.sin(d1) * np.sin(d2) + np.cos(d1) * np.cos(d2) * np.cos(a2 - a1)
    x = np.cos(d2) * np.sin(a2 - a1) / cosc
    y = (np.cos(d1) * np.sin(d2) - np.sin(d1) * np.cos(d2) * np.cos(a2 - a1)) / cosc
    return np.degrees(x) * 3600, np.degrees(y) * 3600


def _inv2(A):
    import numpy as np
    a, b, c, d = A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1]
    det = a * d - b * c
    out = np.empty_like(A)
    out[..., 0, 0] = d / det; out[..., 0, 1] = -b / det; out[..., 1, 0] = -c / det; out[..., 1, 1] = a / det
    return out


def identity_means(ra, dec, C, snr, labels):
    """The inverse-covariance mean position of each group of detections and the covariance of that mean: per group (the
    distinct values of labels, sorted), in the tangent plane of its brightest member (largest |snr|), mean = (sum C^-1)^-1
    sum C^-1 x and Cov = (sum C^-1)^-1 (arcsec^2; C: each detection's 2x2 covariance in arcsec^2, east/north). Returns
    dict(ids, ra, dec (degrees), cov (n,2,2), anchor (index of each group's brightest detection), n_det)."""
    import numpy as np
    ids, inv = np.unique(np.asarray(labels), return_inverse=True)
    snr = np.abs(np.asarray(snr, float))
    order = np.lexsort((-snr, inv))                       # per group, its brightest detection first
    first = np.ones(len(order), bool); first[1:] = inv[order][1:] != inv[order][:-1]
    anchor = np.empty(len(ids), int); anchor[inv[order][first]] = order[first]
    ra, de, C = np.asarray(ra, float), np.asarray(dec, float), np.asarray(C, float)
    a = anchor[inv]
    dx, dy = tangent_offset_arcsec(ra[a], de[a], ra, de)
    Ci = _inv2(C)
    A = np.zeros((len(ids), 2, 2)); b = np.zeros((len(ids), 2))
    np.add.at(A, inv, Ci)
    np.add.at(b, inv, np.einsum('nij,nj->ni', Ci, np.c_[dx, dy]))
    cov = _inv2(A)
    m = np.einsum('nij,nj->ni', cov, b)
    mde = de[anchor] + m[:, 1] / 3600.0
    mra = (ra[anchor] + m[:, 0] / 3600.0 / np.cos(np.radians(de[anchor]))) % 360
    return dict(ids=ids, ra=mra, dec=mde, cov=cov, anchor=anchor, n_det=np.bincount(inv, minlength=len(ids)))


def identity_association(ra1, de1, cov1, ra2, de2, cov2, rho_per_arcsec2, prof, floor_arcsec, p_min, u_cap):
    """Design B's association test between mean positions (arrays of pairs): d = the offset of 2 from 1 (arcsec, 1's tangent
    plane); S = cov1 + cov2 + floor^2 (arcsec^2: the stage-B error floor once); u = sqrt(d^T S^-1 d); f = the offset profile
    prof (t, s1, s2, nu: weight 1 - t of a 2-D Gaussian of scale s1, t of a 2-D Student t of scale s2 and nu degrees of
    freedom) at u as an areal density (per arcsec^2); odds = f / rho (rho: the background density of unrelated sources per
    arcsec^2; prior weight 1, one counterpart); P = odds / (1 + odds). Associated when u <= u_cap and P >= p_min.
    Returns dict(offset_arcsec, u, p, detS (arcsec^4), associated)."""
    import numpy as np
    dx, dy = tangent_offset_arcsec(ra1, de1, ra2, de2)
    S = cov1 + cov2 + (floor_arcsec ** 2) * np.eye(2)[None]
    d = np.c_[dx, dy]
    a, b, c = S[..., 0, 0], S[..., 0, 1], S[..., 1, 1]
    detS = a * c - b * b
    q = (c * d[..., 0] ** 2 - 2 * b * d[..., 0] * d[..., 1] + a * d[..., 1] ** 2) / detS
    t, s1, s2, nu = prof
    r = np.sqrt(detS)
    f = ((1 - t) * np.exp(-q / (2 * s1 * s1)) / (2 * math.pi * s1 * s1 * r)
         + t * (1 + q / (nu * s2 * s2)) ** (-(nu + 2) / 2) / (2 * math.pi * s2 * s2 * r))
    odds = f / rho_per_arcsec2
    p = odds / (1.0 + odds)
    u = np.sqrt(q)
    return dict(offset_arcsec=np.hypot(dx, dy), u=u, p=p, detS=detS, associated=(u <= u_cap) & (p >= p_min))
