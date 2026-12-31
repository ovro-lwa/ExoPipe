"""Stage `tilefill` of the hybrid route (spec plan/specs/hybrid.md 2.14; design choices D7, D8, D9; gate HG13): the band fill field
of a filled hybrid mosaic and the per-tile zero-spacing fill of the hybrid masters. A close port of production
exopipe/phase3/mosaic_tpfill.py (MF) at exopipe main 4c7098c: _read 37, donor_mhz 42, lfss_jysr 46, apod 56, fill_correction 61,
_md5 202, band_increment 211, tile_increment 242, _identity 255, _compact 262, _roundtrip 289, fill_master_unit 306, rename_cleanres
374; and of the ruled caveat of the fill driver exopipe_ops/hybrid_master_lsfill_20261111/run_hybrid_master_lsfill_20261111.py
(HMF 41-44, job_retest 124-143). The tile conversion (omega_zen, n_map, _common_wcs_tile, GRID_N) and get_uniform_rms are v2's
copies (lib/mosaic/coadd_jysr.py, lib/masters/coadd.py), equal to production's line for line.

THE FILL OF NOVEMBER (Gregg 2026-11-11 "Approved", per tile): the band's fill field (the full-sphere correction field of the filled mosaic, l < 12)
is sampled at each master pixel's sky position (bilinear) and converted to the beam-corrected domain (x Omega_zen / n, the inverse of
the mosaic's tile conversion): beam-corrected master += dP; plain master += dP x the diffuse PB. Blanking is unchanged; a finite pixel
off the sky is unchanged (TPOFFSKY counts them).

THE CHANGED FILL (version hybrid_tilefill.FILL_VERSION, card TPVER; 2026-12-31). Two faults of the fill of November were measured
(exopipe_ops/hybrid_repair_20261231/{fill_glow_check,tile_fill_sim,fill_clean}.py):
1. The survey holds Cas A and Cyg A, our images have them subtracted: the fill added their light as a false glow of 0.15 to 0.22 of
   the mean sky out to about 12 to 15 deg. Now the bright sources (SOURCES_OUT) are taken out of the survey AND of our map before the
   multipoles and before the scale s (sources_out). s is measured (scale_s) with the survey's own beam of 2 to 5 deg taken out, at the
   multipoles SCALE_L, from declination SCALE_DEC_MIN north, the mean and dipole out of both maps, and again in the filled map until it settles.
2. One field per band, the mosaic's average deficit, was added to every LST hour. Now each hour gets its own field
   (own_correction): low(e (s survey - hour)) / max(low(e), OWN_FLOOR), low = the fill's multipole weights, e = 0 below elevation
   OWN_EL_LO and around the bright sources, 1 above OWN_EL_HI. The scale s stays the mosaic's (one flux scale per band); the band field is still made, as the proof
   that this code reproduces the filled mosaic, and it gives s and the mosaic's name for the cards.
A mosaic and a hybrid of different fill versions are never mixed (TPVER), and nothing is filled while FILL_RULING is empty.

Differences from production (none changes a pixel of the fill of November):
- constants from the config through bind() (section hybrid_tilefill; the LFSS directory is hybrid_recon.LFSS_DIR + '/healpix');
- every FITS file is read with memmap=False (HG23), and healpy reads with memmap=False;
- a refusal raises TilefillRefusal (production RuntimeError '... - REFUSING');
- output paths are given by the caller (production wrote <out_dir>/<the source's basename>; the v2 work files carry work names);
- the ruled caveat (card TPCAVEAT, hybrid_tilefill.TPCAVEAT_UNITS) is decided BEFORE the write, from the compact check on the
  float32 pixels that are written, and is written with the other cards; production re-tested the staged file and set the card with
  fits.setval (HMF job_retest). The tests then run on the written file as in production, and the record says whether the caveat
  was used;
- D8: TPMOSAIC holds the filled mosaic's full name (CONTINUE cards), not its first 68 characters; so does the band field's TPFILLED;
- D9: GITTAG = this code's version (the writer's); a HISTORY line keeps the GITTAG of the master's build;
- D7: the Release 1 header-repair cards (hybrid_tilefill.REPAIR_KEYS) are carried from the installed Taper master when the unfilled
  master lacks them (the quarantined unfilled masters of 2026-11-11 predate the repair); a card present in both must agree. The
  content test card_superset (lib/hybrid/tests_tilefill.py) checks that the written file holds every card key of the installed file it will
  replace.
"""
import hashlib
import os
import time

import numpy as np
from astropy.io import fits

from exopipe.phase3.core import placement
from exopipe.phase3.core.products import build_name, parse_name
from exopipe.phase3.lib.install.steps_common import md5


class _Healpy:
    """healpy, imported at its first use (the data-free CI has no healpy; recon.py imports it inside each function)."""
    def __getattr__(self, k):
        import healpy
        return getattr(healpy, k)


hp = _Healpy()

READS = set()                                      # every file the stage read; the step records those that are not its own outputs


TPSCALE_TEXT = 's = sqrt(Cl map / Cl LFSS without its beam)'


class TilefillRefusal(RuntimeError):
    """A gate or content test of the tile fill refused (HG13; production raised RuntimeError '... - REFUSING')."""


def test_flux_scale(src, taper_master, mosaics=None):
    """The hybrid src must be on the flux scale (card FLUXVER, first word) of the Taper co-add whose beam map and cards go with it, and,
    when the fill field comes from the configured mosaics, on theirs (mosaics = hybrid_tilefill.MOSAIC_FLUXVER; the mosaics carry no
    such card). The installed and the corrected co-adds of 2026-12 have the same names, grids and night lists."""
    a, b = ((str(fits.getheader(p).get('FLUXVER') or '').split() or [''])[0] for p in (src, taper_master))
    if not a or a != b:
        raise TilefillRefusal(f'{src} is on the flux scale {a or "(no FLUXVER)"}, its co-add {taper_master} on {b or "(no FLUXVER)"} - REFUSING')
    if mosaics is not None and a != mosaics:
        raise TilefillRefusal(f'{src} is on the flux scale {a}, the configured mosaics on {mosaics} (hybrid_tilefill.MOSAIC_FLUXVER): make '
                              f'the mosaics of these hybrids first (--mosaic-out) - REFUSING')
    return a


def bind():
    """Bind the module's constants from the config (production MF 25-29, 192-199; HMF 41-44). Call before any computation."""
    from exopipe.phase3.config import CFG
    T = CFG.hybrid_tilefill
    g = dict(LFSS_DIR=os.path.join(CFG.hybrid_recon.LFSS_DIR, 'healpix'), LFSS_MHZ=tuple(int(f) for f in T.LFSS_MHZ), LMAX=int(T.LMAX),
             APOD=float(T.APOD_DEG), L_LO=int(T.L_LO), L_HI=int(T.L_HI), TILE_RT_NSIDE=int(T.TILE_RT_NSIDE),
             TILE_RT_MAX=float(T.TILE_RT_MAX), COMPACT_K=int(T.COMPACT_K), COMPACT_MED_MAX=float(T.COMPACT_MED_MAX),
             COMPACT_MAX=float(T.COMPACT_MAX), COMPACT_SIG=float(T.COMPACT_SIG),
             TPCAVEAT_UNITS=frozenset(tuple(x) for x in T.TPCAVEAT_UNITS), TPCAVEAT_TEXT=str(T.TPCAVEAT_TEXT),
             REPAIR_KEYS=tuple(T.REPAIR_KEYS), FILL_VERSION=str(T.FILL_VERSION), FILL_RULING=T.FILL_RULING,
             SOURCES_OUT=tuple((str(n), float(a), float(d)) for n, a, d in T.SOURCES_OUT), SURVEY_FWHM_DEG=dict(T.SURVEY_FWHM_DEG),
             SOURCE_BEAMS=float(T.SOURCE_BEAMS), SOURCE_MIN_DEG=float(T.SOURCE_MIN_DEG), SOURCE_RING_DEG=float(T.SOURCE_RING_DEG),
             SOURCE_RING_MIN=float(T.SOURCE_RING_MIN), SCALE_DEC_MIN=float(T.SCALE_DEC_MIN), SCALE_NSIDE=int(T.SCALE_NSIDE),
             SCALE_L=tuple(int(x) for x in T.SCALE_L), SCALE_TOL=float(T.SCALE_TOL), SCALE_PASSES=int(T.SCALE_PASSES), OWN_NSIDE=int(T.OWN_NSIDE),
             OWN_EL_LO=float(T.OWN_EL_LO), OWN_EL_HI=float(T.OWN_EL_HI), OWN_FLOOR=float(T.OWN_FLOOR))
    globals().update(g)
    return g


def _getheader(path, ext=0):
    READS.add(path)
    with fits.open(path, memmap=False) as h:
        return h[ext].header.copy()


def _read(p):
    """A HEALPix map with UNSEEN and non-finite pixels as NaN (MF 37)."""
    READS.add(p)
    kw = {'verbose': False} if 'verbose' in hp.read_map.__code__.co_varnames else {}
    m = hp.read_map(p, memmap=False, **kw)
    return np.where(np.isfinite(m) & (m != hp.UNSEEN), m, np.nan)


def donor_mhz(freq_hz):
    return min(LFSS_MHZ, key=lambda f: abs(f - freq_hz / 1e6))


def lfss_jysr(fmhz, nside):
    """The LFSS map at fmhz in Jy/sr at nside; refuses unless Cygnus A is bright at its equatorial position (MF 46)."""
    m = _read(f'{LFSS_DIR}/healpix-all-sky-rav-rsclean-map-{fmhz}.fits')
    eq = m[hp.ang2pix(hp.get_nside(m), 299.868, 40.734, lonlat=True)]
    if not eq > 2 * np.nanmedian(m[m > 0]):
        raise TilefillRefusal(f'LFSS {fmhz}: Cyg A not bright at its equatorial position - frame assumption wrong; REFUSING')
    K_B, C = 1.380649e-23, 2.99792458e8
    lam = C / (fmhz * 1e6)
    j = np.where(np.isfinite(m) & (m > 0), m * 2 * K_B / lam ** 2 * 1e26, 0.0)
    return hp.ud_grade(j, nside)


def apod(mask):
    a = hp.smoothing(mask.astype(float), fwhm=np.radians(APOD), iter=1); a[~mask] = 0.0
    return a


def require_ruling():
    """The changed fill runs only once hybrid_tilefill.FILL_RULING names the ruling that approves it."""
    if not FILL_RULING:
        raise TilefillRefusal(f'the zero-spacing fill {FILL_VERSION} has no ruling (hybrid_tilefill.FILL_RULING is empty) - REFUSING')


def source_radius(fmhz):
    """The radius [deg] of the disc taken out around a bright source: SOURCE_BEAMS survey beams, at least SOURCE_MIN_DEG."""
    return max(SOURCE_MIN_DEG, SOURCE_BEAMS * max(SURVEY_FWHM_DEG[int(fmhz)]))


def sources_out(m, fmhz):
    """The map m with the disc of source_radius(fmhz) around each bright source (SOURCES_OUT) replaced by a plane fitted to the ring of
    SOURCE_RING_DEG around it (one 3-sigma clip). Non-finite pixels stay. A disc without a finite pixel is left alone. Refuses when a
    disc has less than the fraction SOURCE_RING_MIN of its ring: the plane would be an extrapolation from one side."""
    nside = hp.get_nside(m); out = np.array(m, dtype=np.float64); rad = source_radius(fmhz)
    for name, ra, dec in SOURCES_OUT:
        c = hp.ang2vec(ra, dec, lonlat=True)
        disc = hp.query_disc(nside, c, np.radians(rad))
        if not np.isfinite(m[disc]).any():
            continue
        ring = np.setdiff1d(hp.query_disc(nside, c, np.radians(rad + SOURCE_RING_DEG)), disc, assume_unique=True)
        ok = np.isfinite(m[ring])
        if ok.mean() < SOURCE_RING_MIN:
            raise TilefillRefusal(f'{name}: only {ok.mean():.2f} of the ring of {rad:g} to {rad + SOURCE_RING_DEG:g} deg is inside the '
                                  f'map (limit {SOURCE_RING_MIN:g}), the source cannot be taken out - REFUSING')
        e1 = np.cross([0.0, 0.0, 1.0], c); e1 /= np.linalg.norm(e1); e2 = np.cross(c, e1)

        def base(p):
            v = np.array(hp.pix2vec(nside, p)).T
            return np.c_[np.ones(len(p)), v @ e1, v @ e2]
        g = ring[ok]; A, y = base(g), np.asarray(m[g], dtype=np.float64)
        p = np.linalg.lstsq(A, y, rcond=None)[0]
        res = np.abs(y - A @ p); keep = res <= 3 * 1.4826 * np.median(res)
        p = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
        d = disc[np.isfinite(m[disc])]
        out[d] = base(d) @ p
    return out


def blend(lmax):
    """The weights of the survey per multipole: 1 to L_LO, cosine to 0 at L_HI."""
    ell = np.arange(lmax + 1)
    return np.where(ell <= L_LO, 1.0, np.where(ell >= L_HI, 0.0, 0.5 * (1 + np.cos(np.pi * (ell - L_LO) / (L_HI - L_LO)))))


def survey_beam2(fmhz, lmax):
    """B_l^2 of the survey's own beam: exp(-l (l + 1) (sigma_major^2 + sigma_minor^2) / 2), the widths of SURVEY_FWHM_DEG."""
    ell = np.arange(lmax + 1); a, b = (np.radians(x) / np.sqrt(8 * np.log(2)) for x in SURVEY_FWHM_DEG[int(fmhz)])
    return np.exp(-ell * (ell + 1.0) * (a * a + b * b) / 2)


def scale_s(t, L, fmhz):
    """The brightness scale s of the survey L in our map t, both without the bright sources (t NaN outside the footprint): the square root
    of the summed C_l of t over that of L with the survey's own beam taken out (without this s rises with l: 1.09 to 1.31 between l 10
    and 40 at 50 MHz), at the multipoles SCALE_L, at declinations from SCALE_DEC_MIN north, at SCALE_NSIDE. The mean and the dipole over
    the footprint are taken out of both. What our map lacks below L_HI leaks into the multipoles above at the edge of the footprint;
    therefore SCALE_L begins at L_HI, and s is measured again in the map filled with the last s until it changes by less than SCALE_TOL.
    Closed test on the 408 MHz sky with a known s and 0 to 100% of the multipoles below L_HI missing: 0.5 to 2.5% too low with the beams
    at 50 and 80 MHz, 4 to 5% too low at 35 MHz."""
    def small(x):
        o = hp.ud_grade(np.where(np.isfinite(x), x, hp.UNSEEN), SCALE_NSIDE)
        return np.where(o != hp.UNSEEN, o, np.nan)
    t, L = small(t), small(L); lmax = 2 * SCALE_NSIDE; lo, hi = SCALE_L
    v = np.array(hp.pix2vec(SCALE_NSIDE, np.arange(t.size))); foot = np.isfinite(t)
    k = foot & np.isfinite(L) & (v[2] > np.sin(np.radians(SCALE_DEC_MIN)))
    a, af, w = apod(k), apod(foot), blend(lmax); q = np.sqrt(a[k]); B = np.vstack([np.ones(k.sum()), v[:, k]]).T

    def cl(x):
        c = np.linalg.lstsq(B * q[:, None], x[k] * q, rcond=None)[0]
        y = np.zeros(x.size); y[k] = (x[k] - B @ c) * a[k]
        return hp.alm2cl(hp.map2alm(y, lmax=lmax, iter=1))[lo:hi]
    survey = np.sum(cl(L) / survey_beam2(fmhz, lmax)[lo:hi]); s = float(np.sqrt(np.sum(cl(t)) / survey))
    for _ in range(SCALE_PASSES):
        alm = hp.map2alm(np.where(foot, np.nan_to_num(s * L - t), 0.0) * af, lmax=lmax, iter=1)
        was, s = s, float(np.sqrt(np.sum(cl(t + hp.alm2map(hp.almxfl(alm, w), SCALE_NSIDE))) / survey))
        if abs(s / was - 1) < SCALE_TOL:
            return s
    raise TilefillRefusal(f'the scale s of the survey does not settle ({was:.4f}, then {s:.4f}) - REFUSING')


def fill_correction(t, fmhz):
    """(corr, s, L, mask, am): the mosaic fill's correction field on the FULL sphere (band-limited, l < L_HI): inside the footprint it
    is what the mosaic fill adds; outside it is the same field's smooth continuation (MF 61, with the bright sources out of both maps
    and s from scale_s). L = the survey without the sources."""
    nside = hp.get_nside(t); mask = np.isfinite(t); am = apod(mask)
    t0, L = sources_out(t, fmhz), sources_out(lfss_jysr(fmhz, nside), fmhz)
    s = scale_s(t0, L, fmhz)
    alm_t, alm_L = (hp.map2alm(np.where(mask, x, 0.0) * am, lmax=LMAX, iter=1) for x in (t0, L))
    w = blend(LMAX)
    corr = hp.alm2map(hp.almxfl(alm_L, w * s) - hp.almxfl(alm_t, w), nside)
    return corr, s, L, mask, am


def hour_sky(data, h):
    """(m, el): the beam-corrected hybrid `data` (Jy/beam, header h) in Jy/sr (the mosaic's tile conversion, x n / Omega_zen) and the
    elevation [deg], each the mean over the image pixels in a HEALPix pixel of OWN_NSIDE; NaN where the hour has no finite pixel."""
    from astropy.wcs import WCS
    from exopipe.phase3.lib.mosaic import coadd_jysr as mcj
    w = WCS(h).celestial; ny, nx = data.shape; n = mcj.n_map(w, (ny, nx))
    g = np.isfinite(data) & np.isfinite(n) & (n > 0)
    yy, xx = np.nonzero(g); ra, dec = w.all_pix2world(xx, yy, 0)
    ok = np.isfinite(ra) & np.isfinite(dec)
    p = hp.ang2pix(OWN_NSIDE, ra[ok], dec[ok], lonlat=True); npix = hp.nside2npix(OWN_NSIDE)
    c = np.bincount(p, minlength=npix)
    with np.errstate(invalid='ignore', divide='ignore'):
        m = np.bincount(p, (data[g] * n[g])[ok], npix) / c / mcj.omega_zen(h)
        el = np.degrees(np.arcsin(np.clip(np.bincount(p, n[g][ok], npix) / c, 0.0, 1.0)))
    return m, el


def source_discs(nside, fmhz):
    """True within source_radius(fmhz) of a bright source (SOURCES_OUT)."""
    out = np.zeros(hp.nside2npix(nside), bool)
    for _name, ra, dec in SOURCES_OUT:
        out[hp.query_disc(nside, hp.ang2vec(ra, dec, lonlat=True), np.radians(source_radius(fmhz)))] = True
    return out


def own_correction(m, el, s, fmhz):
    """The fill field of one LST hour on the full sphere [Jy/sr]: low(e (s L - m)) / max(low(e), OWN_FLOOR); m, el = hour_sky, L = the
    survey. e = 0 below elevation OWN_EL_LO, cosine to 1 at OWN_EL_HI, and e = 0 in the discs around the bright sources: the field there
    is the smooth continuation of the field around them (no ring is needed, so a source near the horizon refuses no hour). Both parts are
    band-limited, so the field has no edge. Below OWN_EL_LO it is the smooth continuation of the field above (no data of the hour enter),
    as large as there at most; far below the horizon, where no image pixel lies, the ratio is not meaningful."""
    e = np.where(np.isfinite(m), 0.5 - 0.5 * np.cos(np.pi * np.clip((np.nan_to_num(el) - OWN_EL_LO) / (OWN_EL_HI - OWN_EL_LO), 0, 1)), 0.0)
    e[source_discs(OWN_NSIDE, fmhz)] = 0.0
    if not e.max() > 0.99:
        raise TilefillRefusal('the hour has no sky above the elevation limit of its own fill - REFUSING')
    L = lfss_jysr(fmhz, OWN_NSIDE); lmax = 2 * OWN_NSIDE; w = blend(lmax)

    def low(x):
        return hp.alm2map(hp.almxfl(hp.map2alm(x, lmax=lmax, iter=1), w), OWN_NSIDE)
    return low(np.where(e > 0, e * np.nan_to_num(s * L - m), 0.0)) / np.maximum(low(e), OWN_FLOOR)


def source_cards():
    """The cards of the changed fill that a filled mosaic and a filled hybrid share (beside TPVER)."""
    return [('TPSROUT', (' '.join(n for n, _a, _d in SOURCES_OUT), 'bright sources out of both maps before the fill')),
            ('TPSDEC', (SCALE_DEC_MIN, '[deg] s measured from this declination north'))]


def band_increment(js_unfilled, js_filled, out):
    """The band's fill field on the full sphere -> out (float32 HEALPix, SIGNAL, Jy/sr) (MF 211). Refuses unless the donor is the
    unfilled map's nearest LFSS map, s equals the filled map's TPSCALE (5 digits), the footprints agree, and, inside the footprint,
    unfilled + field reproduces the filled map to float32 storage precision (4 rounding units + 1e-6 of the field's peak). out is the
    caller's temporary name: steps/hybrid.tilefill_field places it at the field's name (core/placement) once its input is checked."""
    if os.path.exists(out):
        raise TilefillRefusal(f'{out} exists - REFUSING')
    hf = _getheader(js_filled, 1); fmhz = int(hf['TPDONMHZ'])
    if hf.get('TPVER') != FILL_VERSION:
        raise TilefillRefusal(f'{js_filled}: fill version {hf.get("TPVER")!r} (card TPVER), this code fills with {FILL_VERSION!r}: a '
                              f'mosaic and its hybrids must have the same fill - REFUSING')
    if fmhz != donor_mhz(float(_getheader(js_unfilled, 1)['FREQ'])):
        raise TilefillRefusal(f'{js_filled}: donor {fmhz} MHz is not the unfilled map\'s nearest LFSS map - REFUSING')
    t, f = _read(js_unfilled), _read(js_filled)
    corr, s, L, mask, am = fill_correction(t, fmhz)
    if round(s, 5) != float(hf['TPSCALE']):
        raise TilefillRefusal(f'{js_filled}: s {s:.6f} is not its TPSCALE {hf["TPSCALE"]} - REFUSING')
    if not np.array_equal(mask, np.isfinite(f)) or not np.all(np.isfinite(corr)):
        raise TilefillRefusal(f'{js_filled}: footprint differs from the unfilled map\'s, or the field is not finite everywhere - REFUSING')
    g = (t + corr).astype(np.float32)
    err = np.abs(g[mask].astype(np.float64) - f[mask]); allow = 4 * 2.0 ** -24 * np.abs(f[mask]) + 1e-6 * np.max(np.abs(corr[mask]))
    ident = float(np.max(err / allow))
    if not ident <= 1.0:
        raise TilefillRefusal(f'{js_filled}: unfilled + field does not reproduce the filled map (identity {ident:.3g}) - REFUSING')
    hdu = fits.BinTableHDU.from_columns([fits.Column(name='SIGNAL', format='E', array=corr.astype(np.float32))])
    for k, v in (('PIXTYPE', 'HEALPIX'), ('ORDERING', 'RING'), ('NSIDE', hp.get_nside(t)), ('COORDSYS', 'C'), ('INDXSCHM', 'IMPLICIT'),
                 ('BUNIT', 'Jy/sr'), ('TPDONMHZ', fmhz), ('TPSCALE', round(s, 5)), ('TPVER', FILL_VERSION)):
        hdu.header[k] = v
    fmd5, umd5 = md5(js_filled), md5(js_unfilled)
    hdu.header['TPFILLED'] = (os.path.basename(js_filled), 'the archived filled map (D8: full name)')
    hdu.header['TPFMD5'] = (fmd5, 'md5 of the archived filled map')
    hdu.header['TPUMD5'] = (umd5, 'md5 of the unfilled map')
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(out + '.part', overwrite=True)
    os.replace(out + '.part', out)
    return dict(out=out, out_md5=md5(out), filled=js_filled, filled_md5=fmd5, unfilled=js_unfilled, unfilled_md5=umd5, donor_mhz=fmhz,
                s=s, identity_rel=ident, footprint_frac=float(mask.mean()), result='PASS')


def tile_increment(h, corr):
    """(dP, wcs): the field at each pixel's sky position (bilinear) x Omega_zen / n on the grid of header h, in Jy/beam of the
    beam-corrected domain (the inverse of the mosaic's tile conversion, native mode); NaN off the sky (MF 242)."""
    from astropy.wcs import WCS
    from exopipe.phase3.lib.mosaic import coadd_jysr as mcj
    w = WCS(h).celestial; ny, nx = int(h['NAXIS2']), int(h['NAXIS1'])
    yy, xx = np.mgrid[0:ny, 0:nx]
    ra, dec = w.all_pix2world(xx.ravel(), yy.ravel(), 0)
    v = np.full(ra.shape, np.nan); ok = np.isfinite(ra) & np.isfinite(dec)
    v[ok] = hp.get_interp_val(corr, ra[ok], dec[ok], lonlat=True)
    return v.reshape(ny, nx) * mcj.omega_zen(h) / mcj.n_map(w, (ny, nx)), w


def _identity(new, old, inc):
    """max over the pixels where all three are finite of |(new - old) - inc| / (4 float32 rounding units of |new| + |old| + 1e-6 of
    the increment's peak) (MF 255); <= 1 passes."""
    m = np.isfinite(new) & np.isfinite(old) & np.isfinite(inc)
    err = np.abs((new - old)[m] - inc[m])
    allow = 4 * 2.0 ** -24 * (np.abs(new[m]) + np.abs(old[m])) + 1e-6 * max(float(np.max(np.abs(inc[m]))), 1e-30)
    return float(np.max(err / allow))


def _compact(new, old, k=None, r_in=3, r_out=6):
    """The k brightest SIGNIFICANT local maxima of the unfilled master (contrast >= COMPACT_SIG x its robust rms):
    |added at the peak - annulus median of what was added| / (peak - annulus median) old, added = new - old (MF 262 took the median of
    the image before and after instead: over a steep background the median then picks other pixels and moves although the added field is
    flat there - 18h 69 MHz, 13.7 deg elevation: 2 per cent for an added field that differs by 3e-5 between source and annulus)."""
    from scipy.ndimage import maximum_filter
    k = COMPACT_K if k is None else k
    o = np.where(np.isfinite(old), old, -np.inf); pk = (maximum_filter(o, size=2 * r_out + 1) == o) & np.isfinite(old)
    yy, xx = np.nonzero(pk); order = np.argsort(old[yy, xx])[::-1]
    yx = np.mgrid[-r_out:r_out + 1, -r_out:r_out + 1]; rr = np.hypot(*yx); ann = (rr >= r_in) & (rr <= r_out)
    f = old[np.isfinite(old)]; rob = 1.4826 * float(np.median(np.abs(f - np.median(f))))
    rel = []
    for i in order:
        y, x = yy[i], xx[i]
        if y < r_out or x < r_out or y + r_out >= old.shape[0] or x + r_out >= old.shape[1]:
            continue
        so, sn = old[y - r_out:y + r_out + 1, x - r_out:x + r_out + 1], new[y - r_out:y + r_out + 1, x - r_out:x + r_out + 1]
        if not (np.all(np.isfinite(so[ann])) and np.all(np.isfinite(sn[ann]))):
            continue
        co, added = old[y, x] - np.median(so[ann]), sn - so
        if co > 0 and co >= COMPACT_SIG * rob:
            rel.append(abs(added[r_out, r_out] - np.median(added[ann])) / co)
        if len(rel) >= k:
            break
    rel = np.array(rel)
    return dict(n=len(rel), sig_min=COMPACT_SIG, robust_rms=rob, median=float(np.median(rel)) if len(rel) else None,
                max=float(np.max(rel)) if len(rel) else None,
                ok=bool(len(rel) == 0 or (np.median(rel) <= COMPACT_MED_MAX and np.max(rel) <= COMPACT_MAX)))


def _roundtrip(added, w, h, lst, corr):
    """The written beam-corrected increment read back through the mosaic's own tile conversion (x n / Omega_zen, bilinear onto the
    LST's common grid, bilinear to HEALPix at NSIDE TILE_RT_NSIDE) against the field there, over HEALPix pixels wholly inside the
    tile (MF 289)."""
    from reproject import reproject_interp, reproject_to_healpix
    from exopipe.phase3.lib.mosaic import coadd_jysr as mcj
    cw = mcj._common_wcs_tile(lst); fin = np.isfinite(added)
    out = []
    for a in (np.where(fin, added, 0.0) * mcj.n_map(w, added.shape) / mcj.omega_zen(h), fin.astype(float)):
        arr, _ = reproject_interp((a, w), cw, shape_out=(mcj.GRID_N, mcj.GRID_N), order='bilinear')
        hpx, _ = reproject_to_healpix((np.nan_to_num(arr), cw), 'icrs', nside=TILE_RT_NSIDE, order='bilinear')
        out.append(np.nan_to_num(hpx))
    back, inside = out[0], out[1] > 0.999
    # the field as tile_increment reads it (bilinear), not ud_grade: the hour's own field is on a coarser grid (OWN_NSIDE), and
    # copying its pixels down compares the smooth image with steps (15h 69 MHz: 0.0202 with ud_grade, 1e-5 with the interpolation)
    c = hp.get_interp_val(corr, *hp.pix2ang(TILE_RT_NSIDE, np.arange(hp.nside2npix(TILE_RT_NSIDE)), lonlat=True), lonlat=True)
    rel = float(np.median(np.abs(back[inside] - c[inside])) / np.median(np.abs(c[inside])))
    return dict(n_pix=int(inside.sum()), rel=rel, ok=bool(inside.sum() > 100 and rel <= TILE_RT_MAX))


def _header_ok(path):
    from exopipe.common.validate_fits_headers import validate_header
    rep = validate_header(path, level='standard'); ok = rep.ok() if callable(rep.ok) else rep.ok
    return bool(ok), [str(e) for e in getattr(rep, 'errors', [])][:5]


def repair_cards(h, taper_master):
    """D7: the Release 1 header-repair cards of the installed Taper master that header h lacks, as [(key, value, comment)]; refuses
    when a card present in both disagrees (the unfilled master would then not be this master's hybrid)."""
    if not taper_master:
        return []
    th = _getheader(taper_master)
    add, bad = [], []
    for k in REPAIR_KEYS:
        if k not in th:
            continue
        if k in h:
            if h[k] != th[k]:
                bad.append(f'{k} {h[k]!r} vs {th[k]!r}')
        else:
            add.append((k, th[k], th.comments[k]))
    if bad:
        raise TilefillRefusal(f'repair card(s) differ from the installed Taper master {os.path.basename(taper_master)}: {bad} - REFUSING')
    return add


def _carry(h, add, taper_master):
    for k, v, c in add:
        h[k] = (v, c)
    if add:
        h['HISTORY'] = (f'Release 1 header-repair cards {" ".join(k for k, _v, _c in add)} carried from the installed Taper master '
                        f'{os.path.basename(taper_master)} (spec D7)')


def fill_master_unit(plain, pbcorr, pb, pb_how, field, outs, lst, scope, w, taper_master=None, expect_md5=None):
    """Write the filled plain and beam-corrected masters of one hybrid unit to outs = {'plain': path, 'pbcorr': path} (their 'lsfill'
    token now holds) and test the WRITTEN files: identity (written - unfilled = the increment at every pixel, float32 precision),
    blanking unchanged, the round trip through the mosaic's tile conversion (beam-corrected), bright compact sources unchanged (or the
    ruled caveat), header valid (MF 306; HMF 124-143). pb = the diffuse PB array on the master grid (float64 of the float32 map),
    pb_how = its source for the record. expect_md5 = {'plain': md5, 'pbcorr': md5}: the md5 each unfilled master must still have when it
    is read (HG13 pinned row or the hybrid record); a different one refuses. Returns the record; result PASS or FAIL."""
    from exopipe.common import phase2_config as pcfg
    from exopipe.phase3.lib.masters.coadd import get_uniform_rms
    from exopipe.phase3.lib.mosaic import coadd_jysr as mcj
    require_ruling()
    hi = _getheader(field, 1)
    if hi.get('TPVER') != FILL_VERSION:
        raise TilefillRefusal(f'{field}: fill version {hi.get("TPVER")!r}, this code fills with {FILL_VERSION!r} - REFUSING')
    hP, hH = _getheader(pbcorr), _getheader(plain)
    for p, h, kind in ((plain, hH, 'plain'), (pbcorr, hP, 'pbcorr')):
        if h.get('TPFILL'):
            raise TilefillRefusal(f'{p} already carries TPFILL - REFUSING')
        pn = parse_name(str(h.get('PRODNAME', '')))
        proc = set(pn.get('proc') or ())
        if 'lsfill' not in proc or 'cleanres' in proc or ('pbcorr' in proc) != (kind == 'pbcorr'):
            raise TilefillRefusal(f'{p}: PRODNAME {h.get("PRODNAME")!r} is not a {kind} hybrid master (lsfill, no cleanres) - REFUSING')
        if os.path.basename(outs[kind]) != h['PRODNAME']:
            raise TilefillRefusal(f'{outs[kind]}: the output name is not the master\'s PRODNAME {h["PRODNAME"]} - REFUSING')
        if pn.get('lst') != lst or pn.get('scope') != scope:
            raise TilefillRefusal(f'{p}: PRODNAME {h["PRODNAME"]} is not of {lst} {scope} - REFUSING')
    for k in ('NAXIS1', 'NAXIS2', 'CTYPE1', 'CTYPE2', 'CRVAL1', 'CRVAL2', 'CRPIX1', 'CRPIX2', 'CDELT1', 'CDELT2', 'BMAJ', 'BMIN'):
        if hP.get(k) != hH.get(k):
            raise TilefillRefusal(f'{plain} / {pbcorr}: {k} differs - REFUSING')
    with fits.open(pbcorr, memmap=False) as hl:
        sky, el = hour_sky(np.squeeze(hl[0].data).astype(np.float64), hP)
    corr = own_correction(sky, el, float(hi['TPSCALE']), int(hi['TPDONMHZ']))
    if not np.all(np.isfinite(corr)):
        raise TilefillRefusal(f'{pbcorr}: its own fill field is not finite everywhere - REFUSING')
    dP, wcs = tile_increment(hP, corr)
    if pb.shape != dP.shape:
        raise TilefillRefusal(f'{pb_how}: shape {pb.shape} is not the master grid {dP.shape} - REFUSING')
    mosaic = str(hi['TPFILLED'])
    rec = dict(plain=plain, pbcorr=pbcorr, pbdiffuse=pb_how, increment=field, increment_md5=md5(field), lst=lst, scope=scope, weighting=w,
               fill_version=FILL_VERSION, own_field_sha256=hashlib.sha256(np.ascontiguousarray(corr)).hexdigest(),
               omega_zen_sr=mcj.omega_zen(hP), taper_master=taper_master, gittag=pcfg.PIPELINE_GITTAG)
    ok_all = True
    for kind, src, inc in (('pbcorr', pbcorr, dP), ('plain', plain, dP * pb)):
        out = outs[kind]
        if os.path.exists(out):
            raise TilefillRefusal(f'{out} exists - REFUSING')
        smd5 = md5(src); READS.add(src)
        if expect_md5 and smd5 != expect_md5[kind]:
            raise TilefillRefusal(f'HG13: {src} has md5 {smd5}, not {expect_md5[kind]} (pinned or recorded) when read - REFUSING')
        with fits.open(src, memmap=False) as hl:
            shp = hl[0].data.shape; old = np.squeeze(hl[0].data).astype(np.float64)
            fin = np.isfinite(old); offsky = int((fin & ~np.isfinite(inc)).sum())
            new = np.where(fin & np.isfinite(inc), old + inc, old)
            n32 = new.astype(np.float32)
            caveat_unit = (lst, scope, w, kind) in TPCAVEAT_UNITS
            pre = _compact(n32.astype(np.float64), old) if caveat_unit else None
            caveat = bool(caveat_unit and not pre['ok'])
            hl[0].data = n32.reshape(shp)
            h = hl[0].header
            add = repair_cards(h, taper_master)
            build = h.get('GITTAG')
            for k, v in (('TPFILL', (True, f'zero-spacing fill: LWA1 LFSS replaces l<{L_LO}, blend to {L_HI}')),
                         ('TPDONOR', ('LWA1 LFSS (Dowell+2017), LEDA zero level', 'donor')), ('TPDONMHZ', (int(hi['TPDONMHZ']), 'donor map frequency [MHz]')),
                         ('TPSCALE', (float(hi['TPSCALE']), TPSCALE_TEXT)), ('TPLLO', (L_LO, 'l below: survey')),
                         ('TPLHI', (L_HI, 'l above: map')), ('TPMOSAIC', (mosaic, 'filled mosaic: gives the scale s (full name)')),
                         ('TPMOSMD5', (hi['TPFMD5'], 'md5 of the filled mosaic')), ('TPSRCMD5', (smd5, 'md5 of the unfilled master')),
                         ('TPTILE', ('dS x Omega_zen / n' + (' x PBdiffuse' if kind == 'plain' else ''), 'own fill of this LST hour')),
                         ('TPVER', (FILL_VERSION, 'fill version, the same as the mosaic\'s')), *source_cards(),
                         ('TPELLO', (OWN_EL_LO, '[deg] elevation: no weight in the own fill below')),
                         ('TPELHI', (OWN_EL_HI, '[deg] elevation: full weight in the own fill above')),
                         ('TPOFFSKY', (offsky, 'finite pixels off the sky: unchanged'))):
                h[k] = v
            if caveat:
                h['TPCAVEAT'] = (TPCAVEAT_TEXT[:68], 'ruled caveat')
            _carry(h, add, taper_master)
            h['GITTAG'] = (pcfg.PIPELINE_GITTAG, h.comments['GITTAG'] if 'GITTAG' in h else 'Pipeline code version')
            if kind == 'plain' and 'IMGRMS' in h:
                old_rms = h['IMGRMS']; n2 = n32.astype(np.float64)
                h['IMGRMS'] = (get_uniform_rms(n2, ~np.isfinite(n2) | (n2 == 0)), h.comments['IMGRMS'])
                h['HISTORY'] = f'IMGRMS before the zero-spacing fill: {old_rms}'
            h['HISTORY'] = (f'lsfill (zero-spacing) {time.strftime("%Y-%m-%d", time.gmtime())}: the fill field of this LST hour (LFSS {hi["TPDONMHZ"]} '
                            f'MHz x {hi["TPSCALE"]} minus the hour, l<{L_LO} blend to {L_HI}) x Omega_zen / n' + (' x PBdiffuse' if kind == 'plain' else '')
                            + f' added ({FILL_RULING})')
            h['HISTORY'] = f'zero-spacing fill written by exopipe {pcfg.PIPELINE_GITTAG}; the hybrid master was built by {build} (spec D9)'
            with placement.atomic(out) as part:       # a new product: the directory's rule (core/placement)
                hl.writeto(part, overwrite=True, output_verify='exception')
        hok, herr = _header_ok(out)
        with fits.open(out, memmap=False) as hl:
            wr = np.squeeze(hl[0].data).astype(np.float64)
        t = dict(out=out, out_md5=md5(out), src_md5=smd5, offsky_finite=offsky, header_valid=hok, header_errors=herr,
                 blanking_unchanged=bool(np.array_equal(np.isfinite(wr), fin)), identity_rel=_identity(wr, old, inc), compact=_compact(wr, old),
                 repair_cards_carried=[k for k, _v, _c in add])
        if kind == 'pbcorr':
            t['roundtrip'] = _roundtrip(wr - old, wcs, hP, lst, corr)
        t['caveat'] = TPCAVEAT_TEXT if caveat else None
        others = t['header_valid'] and t['blanking_unchanged'] and t['identity_rel'] <= 1.0 and t.get('roundtrip', {'ok': True})['ok']
        consistent = caveat == bool(caveat_unit and not t['compact']['ok'])       # the decision before the write holds on the file
        t['result'] = 'PASS' if (others and consistent and (t['compact']['ok'] or caveat)) else 'FAIL'
        ok_all &= t['result'] == 'PASS'; rec[kind] = t
    rec['result'] = 'PASS' if ok_all else 'FAIL'
    return rec


def _data_md5(hdu):
    return hashlib.md5(np.ascontiguousarray(hdu.data).tobytes()).hexdigest()


def cleanres_name(prodname):
    """The CLEAN residual's product name without the 'lsfill' token (MF 374): the one naming rule of the plan and the writer."""
    pn = parse_name(prodname)
    pn['proc'] = [p for p in pn['proc'] if p != 'lsfill']; pn.pop('grammar', None)
    return build_name(**pn)


def rename_cleanres(src, out, taper_master=None):
    """The hybrid CLEAN residual without the 'lsfill' token (it gets no fill), written to out (its new name) with PRODNAME updated and
    a HISTORY line (MF 374); the repair cards carried (D7). Test: data section identical (md5 of the array), PRODNAME = file name and
    parses, header validates."""
    h0 = _getheader(src)
    pn = parse_name(str(h0.get('PRODNAME', '')))
    if not {'lsfill', 'cleanres'} <= set(pn.get('proc') or ()):
        raise TilefillRefusal(f'{src}: PRODNAME {h0.get("PRODNAME")!r} is not an lsfill CLEAN residual - REFUSING')
    name = cleanres_name(h0['PRODNAME'])
    if os.path.basename(out) != name:
        raise TilefillRefusal(f'{out}: not the renamed CLEAN residual {name} - REFUSING')
    if os.path.exists(out):
        raise TilefillRefusal(f'{out} exists - REFUSING')
    READS.add(src)
    smd5 = md5(src)
    with fits.open(src, memmap=False) as hl:
        d0 = _data_md5(hl[0])
        add = repair_cards(hl[0].header, taper_master)
        hl[0].header['PRODNAME'] = (name, hl[0].header.comments['PRODNAME'] if 'PRODNAME' in hl[0].header else 'Phase 3 product name')
        _carry(hl[0].header, add, taper_master)
        hl[0].header['HISTORY'] = (f"renamed {time.strftime('%Y-%m-%d', time.gmtime())}: 'lsfill' token dropped - the CLEAN residual gets no "
                                   'zero-spacing fill (Gregg 2026-11-11 "Approved"); data unchanged')
        with placement.atomic(out) as part:           # a new product: the directory's rule (core/placement)
            hl.writeto(part, overwrite=True, output_verify='exception')
    with fits.open(out, memmap=False) as hl:
        d1 = _data_md5(hl[0]); pr = hl[0].header.get('PRODNAME')
    hok, herr = _header_ok(out)
    rt = parse_name(pr) if pr else {}
    rt.pop('grammar', None)
    ok = d0 == d1 and pr == name and bool(rt) and build_name(**rt) == name and hok
    return dict(src=src, src_md5=smd5, out=out, name=name, out_md5=md5(out), data_md5=d1, data_identical=d0 == d1, prodname_ok=pr == name,
                header_valid=hok, header_errors=herr, repair_cards_carried=[k for k, _v, _c in add], result='PASS' if ok else 'FAIL')
