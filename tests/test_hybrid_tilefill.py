#!/usr/bin/env python3
"""The hybrid route, pull request PR-5 (plan/specs/hybrid.md section 4): the stage tilefill (lib/hybrid/tilefill.py, the content-test
classes of lib/hybrid/tests_tilefill.py, steps/hybrid.tilefill_*).

Data-free (CI):
  1. the constants bound from the config (production MF 25-29, 192-199; HMF 41-45);
  2. the identity and compact-source checks on synthetic maps: an exact increment passes, a changed pixel fails; a bright source
     changed by 5% fails the compact check, a smooth large-scale increment passes it;
  3. the record content tests: a record of the rule passes every test; each rule broken alone fails its own test; the compact check
     failing passes only on a ruled caveat unit that recorded the ruled text;
  4. card_superset (D7): a file lacking a card key of the file it replaces fails;
  5. the sources: work without a hybrid record = no input; pinned refuses a unit rebuilt in --out; pinned finds the unfilled source
     its installed master's TPSRCMD5 names in a pinned manifest, takes the nights from the production record of those sources (none =
     refused), refuses (HG13) when the source changed, refuses a night now excluded and two installed files of a kind; the file a
     product replaces is found by kind, not by name; the dry run's plan reads no md5 and no PB map; the mosaic pair takes the
     first unfilled run holding the twin and refuses 0 or 2 filled maps;
  5a. exclusion per member for wideband and Full units (a night excluded in one member only is no refusal), per night for subbands;
  5c. Full's diffuse PB map: the hybrid_full.PBDIFFUSE_WEIGHTING unit's file, or, where that unit refused and
     hybrid_unit.REFUSED_INSTALLED keeps it, the installed map; no keep, an unfinished writer or no installed map refuses;
  5b. the band field is made once per --out and reused while unchanged; a changed filled mosaic remakes it, a changed unfilled
     mosaic records FAIL (HG13); a record without a compact-source block fails tilefill_compact; a placement refusal of the field
     (placement P4) records FAIL with the placement message, cached for the scope, the field placed before unchanged;
  5d. the changed fill (healpy needed; a synthetic sky): with a smooth deficit of the hour the own fill gives the survey back above
     25 deg elevation; a source present in the survey only or in our image only changes nothing beyond its disc, neither in the hour nor
     in the mosaic field nor in s, while without the source list it does; a source near the horizon refuses no hour, but one with an
     incomplete ring refuses the mosaic; a known s comes back within 3% with 0 to 60% of the largest scales missing and the survey's beam
     in the survey, the sky south of the limit has no part in it, and an s that does not settle refuses; a constant sky in Jy/sr comes
     back from an image in Jy/beam; no ruling, a mosaic or a band field of another fill version refuses, before anything is written;
  6. the plan: the filled names are the masters' product names, the CLEAN residual loses 'lsfill'; pinned re-makes no CLEAN residual.
Cluster parity (not here): 18h 46 MHz Robust -0.75, band field and fill from the pinned 11-11 sources and from the PR-4 work outputs,
against the archived filled masters (data md5), run by hand on lwacalim07.
Run: python tests/test_hybrid_tilefill.py   (or under pytest)
"""
import hashlib
import json
import os
import shutil
import sys
import tempfile
import types

import numpy as np
from astropy.io import fits

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from exopipe.phase3.config import CFG  # noqa: E402
from exopipe.phase3.core.record import NoInput, Refusal  # noqa: E402
from exopipe.phase3.lib.hybrid import tests_tilefill as TT  # noqa: E402
from exopipe.phase3.lib.hybrid import tilefill as TF  # noqa: E402
from exopipe.phase3.steps import hybrid as HS  # noqa: E402

NAME = '46MHz_I_deep_Taper_Robust-0.75_shflux_mdewarp{pb}_dewarped_aligned_coadd_lsrecon_lsfill{cr}_LST18h_20250405-20251014_N015.fits'


def _raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        return str(e)
    raise AssertionError(f'{fn.__name__} did not raise {exc.__name__}')


def _tmp(prefix):
    return tempfile.mkdtemp(prefix=prefix, dir=os.environ.get('TMPDIR') or None)


def test_bind_equals_production():
    g = TF.bind()
    want = dict(LFSS_MHZ=(35, 38, 40, 45, 50, 60, 70, 74, 80), LMAX=256, APOD=3.0, L_LO=8, L_HI=12, TILE_RT_NSIDE=256, TILE_RT_MAX=1e-4,
                COMPACT_K=30, COMPACT_MED_MAX=0.005, COMPACT_MAX=0.02, COMPACT_SIG=10.0,
                TPCAVEAT_TEXT='compact check exceeded at 03h rim, Cygnus X (Gregg 11-11)',
                TPCAVEAT_UNITS=frozenset({('03h', '55MHz', 'R0', 'pbcorr'), ('03h', '59MHz', 'R0', 'pbcorr')}),
                REPAIR_KEYS=('P2RUN', 'SCALE_A', 'FLUXREF', 'ASTREF', 'P1RUN', 'CALBP', 'MDWSTAT'))
    bad = {k: (g[k], v) for k, v in want.items() if g[k] != v}
    assert not bad, bad
    assert g['LFSS_DIR'] == os.path.join(CFG.hybrid_recon.LFSS_DIR, 'healpix')
    assert TF.donor_mhz(46.0e6) == 45 and TF.donor_mhz(82.0e6) == 80 and TF.donor_mhz(18.0e6) == 35


def _healpy():
    import healpy                                         # GitHub's run has it (1.16): a missing healpy is a failure, not a pass
    return healpy


def _synthetic(hp, ns=64, seed=3):
    """(survey sky [arbitrary units, mean 1], declination, elevation of an hour at RA 270 seen from latitude 37.2)."""
    ra, dec = hp.pix2ang(ns, np.arange(hp.nside2npix(ns)), lonlat=True)
    ell = np.arange(65.); cl = np.zeros(65); cl[1:] = ell[1:] ** -2.5
    np.random.seed(seed); g = hp.synfast(cl, ns, lmax=64, new=True, **({'verbose': False} if 'verbose' in hp.synfast.__code__.co_varnames else {}))
    v = np.array(hp.ang2vec(ra, dec, lonlat=True)) @ hp.ang2vec(270.0, 37.2, lonlat=True)
    return 1.0 + 0.15 * g / g.std(), ra, dec, np.degrees(np.arcsin(v))


def _with(**kw):
    """The module's constants replaced for one block."""
    import contextlib

    @contextlib.contextmanager
    def cm():
        old = {k: getattr(TF, k) for k in kw}
        try:
            for k, v in kw.items():
                setattr(TF, k, v)
            yield
        finally:
            for k, v in old.items():
                setattr(TF, k, v)
    return cm()


def test_own_fill_closed():
    hp = _healpy()
    TF.bind(); ns = TF.OWN_NSIDE
    S, ra, dec, el = _synthetic(hp, ns)
    vec = np.array(hp.pix2vec(ns, np.arange(S.size))).T

    def source(name, amp, fwhm=2.1):
        a, d = next((a, d) for n, a, d in TF.SOURCES_OUT if n == name)
        q = np.degrees(np.arccos(np.clip(vec @ hp.ang2vec(a, d, lonlat=True), -1, 1)))
        return amp * np.exp(-4 * np.log(2) * (q / fwhm) ** 2), q
    cyg, qc = source('CygA', 30.0); cas, qs = source('CasA', 25.0)
    alm = hp.map2alm(S, lmax=128, iter=3); deficit = 0.6 * hp.alm2map(hp.almxfl(alm, TF.blend(128)), ns)
    s = 1.25; far = (qc > 6) & (qs > 6) & (el > 25)
    hour = np.where(el > 10, s * (S - deficit), np.nan)
    with _with(lfss_jysr=lambda f, n: S.copy()):
        c0 = TF.own_correction(hour, el, s, 80)
    low = (el > 10) & (el < 17)
    print('field at elevation 10-17: largest %.3f, above 17: %.3f; its error there: rms %.3f, unfilled %.3f' % (np.abs(c0[low]).max(), np.abs(c0[el > 17]).max(),
          np.sqrt(np.mean((hour + c0 - s * S)[low & (qc > 6) & (qs > 6)] ** 2)), np.sqrt(np.mean((hour - s * S)[low & (qc > 6) & (qs > 6)] ** 2))))
    assert np.all(np.isfinite(c0)) and np.abs(c0[low]).max() < 1.1 * np.abs(c0[el > 17]).max()
    gx = hp.get_interp_val(c0, ra[low], dec[low] + 0.9, lonlat=True) - c0[low]      # no step: the largest change over one pixel
    band = np.radians(0.9) * TF.L_HI * np.abs(c0[el > 17]).max()        # the steepest slope of a field without multipoles above L_HI
    assert np.abs(gx).max() < 1.3 * band, (np.abs(gx).max(), band)
    err, before = (hour + c0 - s * S)[far], (hour - s * S)[far]
    print('own fill, smooth deficit: rms before %.3f, after %.4f, largest %.3f' % (np.sqrt(np.mean(before ** 2)), np.sqrt(np.mean(err ** 2)), np.abs(err).max()))
    assert np.sqrt(np.mean(err ** 2)) < 0.03 * s and np.abs(err).max() < 0.08 * s
    # the survey alone holds the two sources
    with _with(lfss_jysr=lambda f, n: S + cyg + cas):
        c1 = TF.own_correction(hour, el, s, 80)
        with _with(SOURCES_OUT=()):
            c2 = TF.own_correction(hour, el, s, 80)
    ring = (qc > 5) & (qc < 10) & (el > 25)
    print('sources in the survey only: change at 5-10 deg from Cyg A with the list %.4f, without it %.3f' % (np.abs(c1 - c0)[ring].max(), np.abs(c2 - c0)[ring].max()))
    assert np.abs(c1 - c0).max() < 0.02 * s and np.abs(c2 - c0)[ring].max() > 0.05 * s
    # our image alone holds a source (parts of Tau A, Vir A and Her A stay in it)
    with _with(lfss_jysr=lambda f, n: S.copy()):
        c3 = TF.own_correction(hour + cyg, el, s, 80)
        with _with(SOURCES_OUT=()):
            c4 = TF.own_correction(hour + cyg, el, s, 80)
    assert np.abs(c3 - c0).max() < 0.02 * s and np.abs(c4 - c0)[ring].max() > 0.05 * s
    # a source at the edge of the used sky, half of its ring below the horizon, refuses no hour (Cas A at 18 MHz, LST 08h)
    a, d = next((a, d) for n, a, d in TF.SOURCES_OUT if n == 'CasA')
    low_el = np.degrees(np.arcsin(vec @ hp.ang2vec((a + 180) % 360, 90 - (d - 18) + 0.0, lonlat=True)))      # an hour with Cas A near elevation 18
    assert 12 < low_el[hp.ang2pix(ns, a, d, lonlat=True)] < 25
    seen = np.where(low_el > 10, s * (S - deficit), np.nan)
    with _with(lfss_jysr=lambda f, n: S.copy()):
        c5 = TF.own_correction(seen, low_el, s, 35)
    k = (low_el > 25) & (qs > 9)
    assert np.sqrt(np.mean((seen + c5 - s * S)[k] ** 2)) < 0.04 * s


def test_scale():
    """s of the mosaic: a known s = 1.25 comes back with the survey's beam in the survey, whatever is missing below l 12."""
    hp = _healpy(); TF.bind(); ns = 128
    S, ra, dec, _el = _synthetic(hp, ns); alm = hp.map2alm(S, lmax=2 * ns, iter=3); s = 1.25
    vec = np.array(hp.pix2vec(ns, np.arange(S.size))).T; survey = hp.alm2map(hp.almxfl(alm, np.sqrt(TF.survey_beam2(50, 2 * ns))), ns)
    a, d = TF.SOURCES_OUT[1][1:]; cyg = 30.0 * np.exp(-4 * np.log(2) * (np.degrees(np.arccos(np.clip(vec @ hp.ang2vec(a, d, lonlat=True), -1, 1))) / 3.2) ** 2)
    low = hp.alm2map(hp.almxfl(alm, TF.blend(2 * ns)), ns); ours = lambda miss: np.where(dec > -40, s * (S - miss * low), np.nan)

    def found(t, L=survey, **kw):
        with _with(lfss_jysr=lambda f, n: L.copy(), **kw):
            return TF.fill_correction(t, 50)[:2]
    got = [found(ours(miss))[1] for miss in (0.0, 0.3, 0.6)]; m0, s0 = found(ours(0.3))
    print('s with 0, 30, 60%% of the multipoles below 12 missing (true 1.25): %.3f %.3f %.3f' % tuple(got))
    assert max(abs(x / s - 1) for x in got) < 0.03
    one = {f: (1e-3, 1e-3) for f in TF.SURVEY_FWHM_DEG}
    assert found(ours(0.3), SURVEY_FWHM_DEG=one, SOURCE_MIN_DEG=1.35 * 3.4)[1] > 1.05 * s0                # the beam not taken out
    for t, L in ((ours(0.3), survey + cyg), (ours(0.3) + cyg, survey)):                       # a source in one of the two maps only
        m1, s1 = found(t, L)
        assert abs(s1 / s0 - 1) < 0.005 and np.abs(m1 - m0).max() < 0.03 * s, (s1, np.abs(m1 - m0).max())
        assert abs(found(t, L, SOURCES_OUT=())[1] / s0 - 1) > 0.03
    south = ours(0.3) + np.where(dec < -32, 1.0 * (S - 1), 0.0)                                 # brighter structure south of the limit
    assert abs(found(south)[1] / s0 - 1) < 0.02 < abs(found(south, SCALE_DEC_MIN=-50.0)[1] / s0 - 1)
    assert 'does not settle' in _raises(TF.TilefillRefusal, found, ours(0.6), SCALE_PASSES=1)


def test_hour_sky():
    """A constant sky of 2.5e5 Jy/sr in an image in Jy/beam comes back, with the elevation of each place."""
    from astropy.wcs import WCS
    hp = _healpy(); TF.bind(); n, cd, bright = 400, 0.3, 2.5e5
    h = fits.Header()
    for k, v in dict(NAXIS=2, NAXIS1=n, NAXIS2=n, CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=100.0, CRVAL2=37.24, CRPIX1=n / 2 + 1, CRPIX2=n / 2 + 1,
                     CDELT1=-cd, CDELT2=cd, BMAJ=1.5, BMIN=1.0, BPA=0.0).items():
        h[k] = v
    y, x = np.indices((n, n)); r2 = ((x - n / 2) ** 2 + (y - n / 2) ** 2) * np.radians(cd) ** 2
    omega = np.pi / (4 * np.log(2)) * np.radians(1.5) * np.radians(1.0)                         # of the beam at the zenith [sr]
    with np.errstate(invalid='ignore'):
        data = np.where(r2 < 0.99, bright * omega / np.sqrt(1 - r2), np.nan)                     # the beam covers 1/n times more sky off the zenith
    m, el = TF.hour_sky(data, h); k = np.isfinite(m) & (el > 15)
    ra, dec = hp.pix2ang(TF.OWN_NSIDE, np.nonzero(k)[0], lonlat=True)
    true = np.degrees(np.arcsin(hp.ang2vec(ra, dec, lonlat=True) @ hp.ang2vec(100.0, 37.24, lonlat=True)))
    assert k.sum() > 10000 and np.abs(m[k] / bright - 1).max() < 1e-3 and np.abs(el[k] - true).max() < 1.0


def test_sources_out_edges():
    hp = _healpy()
    TF.bind(); S, ra, dec, el = _synthetic(hp); name, a, d = next(x for x in TF.SOURCES_OUT if x[0] == 'HerA')
    v = np.array(hp.pix2vec(64, np.arange(S.size))).T; c = hp.ang2vec(a, d, lonlat=True); q = np.degrees(np.arccos(np.clip(v @ c, -1, 1)))
    side = (v - (v @ c)[:, None] * c) @ np.array([0, 0, 1.0]) > 0
    cut = np.where((q < 12) & side & (q > 1), np.nan, S)                    # half of the sky around the source is missing
    assert 'HerA' in _raises(TF.TilefillRefusal, TF.sources_out, np.where((q < 12) & (q > 3.05) & (~side | (q < 5.5)), np.nan, S), 80)
    assert np.array_equal(np.isfinite(TF.sources_out(cut, 80)), np.isfinite(cut))     # blanked pixels stay blanked
    none = np.where(q < 3.5, np.nan, S); o = TF.sources_out(none, 80); k = q < 20             # a source outside the map is left alone
    assert np.array_equal(o[k], none[k], equal_nan=True)
    assert TF.source_radius(80) == 3.0 and abs(TF.source_radius(35) - 1.35 * 4.8) < 1e-9
    plane = 2.0 + 0.3 * v[:, 0] - 0.5 * v[:, 2]                              # a plane is given back
    assert np.abs(TF.sources_out(plane, 80) - plane).max() < 2e-3


def test_fill_version_and_ruling():
    TF.bind(); d = _tmp('fillver_')
    try:
        with _with(FILL_RULING=None):
            assert 'no ruling' in _raises(TF.TilefillRefusal, TF.require_ruling)
        from exopipe.phase3.lib.mosaic import fill as MF
        f = os.path.join(d, 'filled.fits'); outs = dict(plain=f'{d}/a.fits', pbcorr=f'{d}/b.fits')
        unit = lambda: TF.fill_master_unit(f, f, None, '', f, outs, '18h', '46MHz', 'R075')
        old = TF.bind
        with _with(FILL_RULING=None, bind=lambda: None):                     # both entries refuse before they read or write anything
            assert 'no ruling' in _raises(TF.TilefillRefusal, unit)
            assert 'no ruling' in _raises(TF.TilefillRefusal, MF.fill_file, f, f'{d}/out.fits')
        assert TF.bind is old and not os.listdir(d)
        with _with(FILL_RULING='R-TEST'):
            TF.require_ruling()
        for ver in (None, 'zs-fill-1'):
            hdu = fits.BinTableHDU.from_columns([fits.Column(name='SIGNAL', format='E', array=np.ones(48, 'f4'))])
            hdu.header['TPDONMHZ'] = 80; hdu.header['TPSCALE'] = 1.0
            if ver:
                hdu.header['TPVER'] = ver
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(f, overwrite=True)
            assert 'fill version' in _raises(TF.TilefillRefusal, TF.band_increment, f, f, os.path.join(d, 'x.fits'))
            with _with(FILL_RULING='R-TEST'):                                # a band field of another version
                assert 'fill version' in _raises(TF.TilefillRefusal, unit)
        assert os.listdir(d) == ['filled.fits']
        keys = [k for k, _v in TF.source_cards()]
        assert set(keys) | {'TPVER', 'TPELLO', 'TPELHI'} <= set(TT.FILL_CARDS)
    finally:
        shutil.rmtree(d)


def _sky(seed=1, n=200):
    r = np.random.default_rng(seed)
    old = r.normal(0, 1.0, (n, n))
    yy, xx = np.mgrid[0:n, 0:n]
    for i in range(40):                                   # 40 significant compact sources (contrast >> 10 x the robust rms)
        y, x = r.integers(10, n - 10, 2)
        old += (50 + 5 * i) * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2.0)
    old[:3] = np.nan                                      # a blanked strip
    return old, yy, xx


def test_identity_and_compact():
    TF.bind()
    old, yy, xx = _sky()
    inc = 0.5 + 1e-3 * yy                                 # a smooth large-scale increment
    new = (old + inc).astype(np.float32).astype(np.float64)
    assert TF._identity(new, old, inc) <= 1.0
    bad = new.copy(); bad[100, 100] += 1.0
    assert TF._identity(bad, old, inc) > 1.0
    c = TF._compact(new, old)
    assert c['ok'] and c['n'] == 30, c                    # the 30 brightest significant maxima, unchanged contrast
    o = np.where(np.isfinite(old), old, -np.inf)
    y, x = np.unravel_index(np.argmax(o), o.shape)
    hit = new.copy(); hit[y, x] += 0.05 * (old[y, x] - np.nanmedian(old))     # the brightest source changed by ~5%
    c2 = TF._compact(hit, old)
    assert not c2['ok'] and c2['max'] > 0.02, c2
    # a source on a steep, uneven background (18h 69 MHz, 13.7 deg elevation): the added field slopes but is flat around the source
    r = np.random.default_rng(3); y, x = 100, 60
    rim = r.normal(0, 0.2, old.shape) + 40.0 * ((abs(xx - x) <= 9) & (yy >= y - 1) & (yy <= y + 9)); rim[y, x] += 60.0; slope = -5.0 - 0.4 * (yy - y)
    c3 = TF._compact((rim + slope).astype(np.float32).astype(np.float64), rim)
    assert c3['n'] >= 1 and c3['max'] < 1e-3, c3          # the median of the ring before and after would differ by more than 2 per cent
    k = [np.median((rim + f * slope)[y - 6:y + 7, x - 6:x + 7][np.abs(np.hypot(*np.mgrid[-6:7, -6:7]) - 4.5) <= 1.5]) for f in (0, 1)]
    assert abs((k[1] - k[0]) - slope[y, x]) / (rim[y, x] - k[0]) > 0.02, k
    c4 = TF._compact(rim + slope + 3.0 * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 2.0), rim)
    assert not c4['ok'], c4                               # a fill that adds 5 per cent to the source itself still fails


def test_roundtrip():
    """The written increment of an hour's own (coarse) field comes back through the mosaic's tile conversion; the field of another hour, and the
    field shifted by one image pixel of a co-add (0.04 deg) fail."""
    hp = _healpy(); TF.bind(); n, cd = 1400, 0.085; h = fits.Header()
    for k, v in dict(NAXIS=2, NAXIS1=n, NAXIS2=n, CTYPE1='RA---SIN', CTYPE2='DEC--SIN', CRVAL1=187.5, CRVAL2=37.24, CRPIX1=n / 2 + 1, CRPIX2=n / 2 + 1,
                     CDELT1=-cd, CDELT2=cd, BMAJ=1.5, BMIN=1.0, BPA=0.0).items():
        h[k] = v
    r = np.random.default_rng(5); lmax = 2 * TF.OWN_NSIDE; size = hp.Alm.getsize(lmax); a = r.normal(size=size) + 1j * r.normal(size=size)
    a[hp.Alm.getlm(lmax)[1] == 0] = a[hp.Alm.getlm(lmax)[1] == 0].real; w = TF.blend(lmax)

    def field(dra):                                       # l < 12, seen from a sky turned by dra [deg]
        m_ = hp.Alm.getlm(lmax)[1]
        return hp.alm2map(hp.almxfl(a * np.exp(1j * m_ * np.radians(dra)), w), TF.OWN_NSIDE)
    c = field(0.0); inc, wcs = TF.tile_increment(h, c)
    good = TF._roundtrip(inc, wcs, h, '12h', c); assert good['ok'] and good['rel'] < 0.8 * TF.TILE_RT_MAX, good
    for turn in (15.0, 0.04):
        bad = TF._roundtrip(inc, wcs, h, '12h', field(turn)); print('   field turned by', turn, 'deg:', bad['rel']); assert not bad['ok'], (turn, bad)


def _record(path, lst='18h', scope='46MHz', w='R075', **over):
    t = dict(identity_rel=0.12, blanking_unchanged=True, compact=dict(n=30, median=1e-4, max=1e-3, ok=True), caveat=None,
             header_valid=True, out='/nonexistent', out_md5='x')
    rec = dict(lst=lst, scope=scope, weighting=w, source='work', result='PASS',
               pbcorr=dict(t, roundtrip=dict(n_pix=290000, rel=1.4e-5, ok=True)), plain=dict(t))
    for k, v in over.items():
        kind, key = k.split('__')
        rec[kind][key] = v
    with open(path, 'w') as f:
        json.dump(rec, f)
    return path


def test_record_content_tests():
    d = _tmp('tf_rec_')
    try:
        p = _record(os.path.join(d, 'r.json'))
        for fn in (TT.tilefill_identity, TT.tilefill_blanking, TT.tilefill_compact, TT.tilefill_roundtrip):
            assert fn(p)[0], fn.__name__
        assert TT.tilefill_record_unit(p, lst='18h', scope='46MHz', weighting='R075')[0]
        assert not TT.tilefill_record_unit(p, lst='19h', scope='46MHz', weighting='R075')[0]
        assert not TT.tilefill_identity(_record(p, plain__identity_rel=1.5))[0]
        assert not TT.tilefill_blanking(_record(p, pbcorr__blanking_unchanged=False))[0]
        assert not TT.tilefill_roundtrip(_record(p, pbcorr__roundtrip=dict(n_pix=290000, rel=0.05, ok=False)))[0]
        assert not TT.tilefill_roundtrip(_record(p, pbcorr__roundtrip=dict(n_pix=50, rel=1e-5, ok=False)))[0]
        failc = dict(n=30, median=1e-3, max=0.08, ok=False)
        assert not TT.tilefill_compact(_record(p, pbcorr__compact=failc))[0]                     # not a ruled caveat unit
        txt = CFG.hybrid_tilefill.TPCAVEAT_TEXT
        ruled = dict(lst='03h', scope='55MHz', w='R0')
        assert TT.tilefill_compact(_record(p, pbcorr__compact=failc, pbcorr__caveat=txt, **ruled))[0]
        assert not TT.tilefill_compact(_record(p, pbcorr__compact=failc, **ruled))[0]           # the caveat was not recorded
        assert not TT.tilefill_compact(_record(p, plain__compact=failc, plain__caveat=txt, **ruled))[0]   # ruled for pbcorr only
        assert not TT.tilefill_compact(_record(p, pbcorr__caveat=txt, **ruled))[0]             # a caveat on a passing check
        assert not TT.tilefill_compact(_record(p, plain__compact=None))[0]                      # no compact block is no pass
        assert not TT.tilefill_compact(_record(p, plain__compact=dict(median=0.0, max=0.0)))[0]    # nor one without n and ok
        assert not TT.tilefill_product_md5(_record(p))[0]                                       # the products are not there
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _fits(path, data=None, **cards):
    h = fits.Header()
    for k, v in cards.items():
        h[k] = v
    fits.PrimaryHDU(np.zeros((4, 4), np.float32) if data is None else data, h).writeto(path, overwrite=True)
    return path


def test_card_superset():
    d = _tmp('tf_cards_')
    try:
        old = _fits(os.path.join(d, 'old.fits'), P2RUN='a', MDWSTAT='applied', TPFILL=True)
        assert TT.card_superset(_fits(os.path.join(d, 'new.fits'), P2RUN='a', MDWSTAT='applied', TPFILL=True, GITTAG='x'), old)[0]
        ok, n, why = TT.card_superset(_fits(os.path.join(d, 'new2.fits'), P2RUN='a', TPFILL=True), old)
        assert not ok and n == 1 and 'MDWSTAT' in why, why
        assert TT.card_superset(old, None)[0]
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_flux_scale():
    """A hybrid is filled only on the flux scale of its co-add and, with the configured mosaics, of theirs; tilefill_unit refuses before
    it makes the band field."""
    d = _tmp('tf_flux_')
    old, new = 'fluxcorr-v2-20261001', 'fluxcorr-v3-20261229'
    try:
        assert old != new
        h2, t2 = (_fits(os.path.join(d, n), FLUXVER=old + ' (text)') for n in ('h2.fits', 't2.fits'))
        h3, t3 = (_fits(os.path.join(d, n), FLUXVER=new) for n in ('h3.fits', 't3.fits'))
        none = _fits(os.path.join(d, 'none.fits'))
        assert TF.test_flux_scale(h2, t2, old) == old and TF.test_flux_scale(h3, t3) == new
        assert 'its co-add' in _raises(TF.TilefillRefusal, TF.test_flux_scale, h2, t3)       # an installed hybrid, the corrected co-add
        assert 'configured mosaics' in _raises(TF.TilefillRefusal, TF.test_flux_scale, h3, t3, old)   # a new hybrid, the old mosaics
        for a, b in ((none, t3), (h3, none), (none, none)):
            assert 'no FLUXVER' in _raises(TF.TilefillRefusal, TF.test_flux_scale, a, b)

        class Refused(Exception):
            pass

        class U:
            def add_input(self, p):
                pass

            def refuse(self, why):
                raise Refused(why)

        def field(*a):
            raise Refused('reached the band field')
        from exopipe.phase3.lib.hybrid import recon as REC
        keep = HS._manifest_rows, HS.tilefill_source, HS.tilefill_field, REC.bind, REC.installed_master
        scale = CFG.hybrid_tilefill.MOSAIC_FLUXVER
        try:
            CFG.hybrid_tilefill.MOSAIC_FLUXVER = old
            HS._manifest_rows = lambda T: {}; HS.tilefill_field = field; REC.bind = lambda: None
            for src, tap, mosaic_out, want in ((h3, t3, None, 'configured mosaics'), (h3, t3, d, 'reached the band field'),
                                               (h2, t3, d, 'its co-add'), (h2, t2, None, 'reached the band field')):
                HS.tilefill_source = lambda *a, **k: dict(src={'plain': (src, '', '')}, reads=[])
                REC.installed_master = lambda *a, **k: (tap, tap)
                assert want in _raises(Refused, HS.tilefill_unit, U(), '18h', '78MHz', 'R075', d, 'work', mosaic_out), (src, tap, want)
        finally:
            HS._manifest_rows, HS.tilefill_source, HS.tilefill_field, REC.bind, REC.installed_master = keep
            CFG.hybrid_tilefill.MOSAIC_FLUXVER = scale
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_sources_and_plan():
    d = _tmp('tf_src_')
    try:
        out = os.path.join(d, 'w')
        os.makedirs(os.path.join(out, '18h_46MHz'))
        assert 'no hybrid record' in _raises(NoInput, _source, d, out, {}, 'work')
        # pinned: installed filled masters naming their unfilled sources by md5; the production record of those sources lists the nights
        arch, q = os.path.join(d, 'H', '18h', '46MHz'), os.path.join(d, 'Q')
        os.makedirs(arch); os.makedirs(q)
        rows, md = {}, {}
        for kind, pb in (('plain', ''), ('pbcorr', '_pbcorr')):
            n = NAME.format(pb=pb, cr='')
            src = _fits(os.path.join(q, n), PRODNAME=n)
            md[kind] = rows[src] = hashlib.md5(open(src, 'rb').read()).hexdigest()
            _fits(os.path.join(arch, n), PRODNAME=n, TPFILL=True, TPSRCMD5=md[kind])
        cr = _fits(os.path.join(arch, NAME.format(pb='', cr='_cleanres').replace('_lsfill_cleanres_', '_cleanres_')))
        _fits(os.path.join(arch, 'PBdiffuse_deep_46MHz.fits'), data=np.ones((4, 4), np.float32))
        assert 'nights are unknown' in _raises(TF.TilefillRefusal, _source, d, out, rows, 'pinned')     # no production record
        rj = os.path.join(d, 'R1', '18h_46MHz', 'R075_hybrid.json')
        os.makedirs(os.path.dirname(rj))
        with open(rj, 'w') as f:
            json.dump(dict(product=dict(md5=md['plain']), product_pbcorr=dict(md5=md['pbcorr']),
                           span=dict(nights=[dict(date='2025-04-08'), dict(date='2025-04-05')])), f)
        old = (CFG.hybrid.ARCHIVE_HYBRID, CFG.hybrid.LSRECON_RUNS)
        rj2 = os.path.join(d, 'R2', '18h_46MHz', 'R075_hybrid.json')        # a second run carrying the same record: one product
        os.makedirs(os.path.dirname(rj2))
        shutil.copy(rj, rj2)
        assert _source(d, out, rows, 'pinned', runs=('R1', 'R2'))['nights'] == ['2025-04-05', '2025-04-08']
        with open(rj2, 'w') as f:                                             # ... but one that disagrees on the nights refuses
            json.dump(dict(product=dict(md5=md['plain']), product_pbcorr=dict(md5=md['pbcorr']), span=dict(nights=[dict(date='2025-04-08')])), f)
        assert '2 distinct' in _raises(TF.TilefillRefusal, _source, d, out, rows, 'pinned', runs=('R1', 'R2'))
        s = _source(d, out, rows, 'pinned')
        assert s['source'] == 'pinned' and set(s['src']) == {'plain', 'pbcorr'}, s
        assert all(s['src'][k][0] in rows and s['src'][k][2] == md[k] for k in s['src']) and s['pb'].shape == (4, 4)
        assert s['nights'] == ['2025-04-05', '2025-04-08'] and rj in s['reads'], s
        assert s['replaces']['plain'] == os.path.join(arch, NAME.format(pb='', cr='')) and s['replaces']['cleanres'] == cr, s['replaces']
        old_ri = dict(CFG.hybrid_unit.REFUSED_INSTALLED)
        rd = os.path.join(out, '_records', 'hybrid')
        try:                                        # a cell kept by ruling (refused in --out): work fills it as pinned
            CFG.hybrid_unit.REFUSED_INSTALLED[('18h', '46MHz', 'R075')] = 'keep'
            assert not HS.kept_cell(out, '18h', '46MHz', 'R075')                    # no records: not refused in this run
            assert 'no hybrid record' in _raises(NoInput, _source, d, out, rows, 'work')
            os.makedirs(rd)
            for unit, stt in (('stack.18h_46MHz_R075', 'done'), ('recon.18h_46MHz_R075', 'refused')):
                with open(os.path.join(rd, unit + '.json'), 'w') as f:
                    json.dump(dict(status=stt, reason='synthetic'), f)
            assert HS.kept_cell(out, '18h', '46MHz', 'R075')
            sk = _source(d, out, rows, 'work')
            assert sk['source'] == 'pinned' and sk['src'] == s['src'] and sk['nights_from'] == s['nights_from'], sk
            hj = os.path.join(out, '18h_46MHz', 'R075_hybrid.json')            # a stale hybrid record does not make it rebuilt
            with open(hj, 'w') as f:
                f.write('{}')
            with open(os.path.join(rd, 'hybrid.18h_46MHz_R075.json'), 'w') as f:
                json.dump(dict(status='done', reason=''), f)
            assert HS.kept_cell(out, '18h', '46MHz', 'R075') and _source(d, out, rows, 'work')['source'] == 'pinned'
            CFG.hybrid_unit.REFUSED_INSTALLED[('18h', '46MHz', 'R075')] = 'quarantine'
            assert not HS.kept_cell(out, '18h', '46MHz', 'R075')
            assert 'refused in the work run at stage recon' in _raises(Refusal, _source, d, out, rows, 'work')
            os.remove(hj)
            assert 'no hybrid record' in _raises(NoInput, _source, d, out, rows, 'work')
        finally:
            CFG.hybrid_unit.REFUSED_INSTALLED.clear()
            CFG.hybrid_unit.REFUSED_INSTALLED.update(old_ri)
            shutil.rmtree(os.path.join(out, '_records'), ignore_errors=True)
        assert '2025-04-08' in _raises(TF.TilefillRefusal, _source, d, out, rows, 'pinned', excluded=('2025-04-08',))
        plan = HS.tilefill_plan(out, '18h', '46MHz', 'R075', s)
        assert [c for _p, c in plan] == ['hybrid_filled_master', 'hybrid_filled_master', 'hybrid_tilefill_record'], plan
        assert os.path.basename(plan[1][0]) == NAME.format(pb='_pbcorr', cr='') and '/tilefill/' in plan[0][0]
        with open(s['src']['plain'][0], 'ab') as f:                         # the pinned source changed
            f.write(b'\0' * 2880)
        assert 'HG13' in _raises(TF.TilefillRefusal, _source, d, out, rows, 'pinned')
        sp = _source(d, out, rows, 'pinned', plan_only=True)                # the dry run computes no md5 and reads no PB map
        assert sp['pb'] is None and sp['source'] == 'pinned'
        _fits(os.path.join(arch, NAME.format(pb='', cr='').replace('N015', 'N016')), PRODNAME='x')     # two installed of a kind
        assert 'more than one' in _raises(TF.TilefillRefusal, _source, d, out, rows, 'pinned')
        # a unit rebuilt in --out is filled from the work run, never pinned
        os.remove(os.path.join(arch, NAME.format(pb='', cr='').replace('N015', 'N016')))
        with open(os.path.join(out, '18h_46MHz', 'R075_hybrid.json'), 'w') as f:
            f.write('{}')
        assert 'rebuilt in --out' in _raises(Refusal, _source, d, out, rows, 'pinned')
        rd = os.path.join(out, '_records', 'hybrid')                       # a recon rerun refused after the hybrid was made: stale
        os.makedirs(rd)
        for unit, st in (('hybrid.18h_46MHz_R075', 'done'), ('recon.18h_46MHz_R075', 'refused'), ('stack.18h_46MHz_R075', 'done')):
            json.dump(dict(status=st, reason='synthetic'), open(os.path.join(rd, unit + '.json'), 'w'))
        assert 'refused in the work run at stage recon' in _raises(Refusal, _source, d, out, rows, 'work')
        shutil.rmtree(os.path.join(out, '_records'))
        # the work plan: the CLEAN residual renamed without lsfill
        sw = dict(source='work', src={'plain': ('/a', NAME.format(pb='', cr='')), 'pbcorr': ('/b', NAME.format(pb='_pbcorr', cr='')),
                                      'cleanres': ('/c', NAME.format(pb='', cr='_cleanres'))})
        plan = HS.tilefill_plan(out, '18h', '46MHz', 'R075', sw)
        assert [c for _p, c in plan][2] == 'hybrid_cleanres_renamed'
        assert os.path.basename(plan[2][0]) == NAME.format(pb='', cr='_cleanres').replace('_lsfill_cleanres_', '_cleanres_')
        assert (CFG.hybrid.ARCHIVE_HYBRID, CFG.hybrid.LSRECON_RUNS) == old
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_full_diffuse_kept_cell():
    """5c. A Full unit reads the cell's diffuse PB map from the hybrid_full.PBDIFFUSE_WEIGHTING unit's file; where that unit refused
    and hybrid_unit.REFUSED_INSTALLED keeps it, the installed map (the kept cell's); without the keep, or with the writer unfinished
    rather than refused, or with no installed map, it refuses."""
    from exopipe.phase3.core import exclusions
    from exopipe.phase3.lib.hybrid import pairs
    d = _tmp('tf_fdiff_')
    old = (CFG.hybrid.ARCHIVE_HYBRID, dict(CFG.hybrid_unit.REFUSED_INSTALLED), exclusions.for_tier, HS.excluded_in_unit)
    try:
        out, pw = os.path.join(d, 'w'), CFG.hybrid_full.PBDIFFUSE_WEIGHTING
        w = 'R075' if pw == 'R0' else 'R0'
        cell = os.path.join(out, '18h_Full')
        os.makedirs(cell)
        prods = {}
        for k, n in (('product', 'a.fits'), ('product_pbcorr', 'b.fits')):
            p = _fits(os.path.join(cell, n))
            prods[k] = dict(path=p, prodname=n, md5=hashlib.md5(open(p, 'rb').read()).hexdigest())
        def hybrid_record(**judged):
            with open(os.path.join(cell, f'{w}_hybrid.json'), 'w') as f:
                json.dump(dict(prods, product_cleanres=None, span=dict(nights=[dict(date='2025-04-05')]), **judged), f)
        passed = dict(rows=[], limits=pairs.flux_limits(), max_of_limit=pairs.MAX_FLUX, verdict='pass')
        rd = os.path.join(out, '_records', 'hybrid')
        os.makedirs(rd)

        def rec(wt, status):
            with open(os.path.join(rd, f'full.18h_Full_{wt}.json'), 'w') as f:
                json.dump(dict(status=status, reason='synthetic'), f)
        rec(w, 'done')
        rec(pw, 'refused')
        arch = os.path.join(d, 'H', '18h', 'Full')
        os.makedirs(arch)
        mp = _fits(os.path.join(arch, 'PBdiffuse_deep_Full.fits'), data=np.full((4, 4), 0.5, np.float32))
        setattr(CFG.hybrid, 'ARCHIVE_HYBRID', os.path.join(d, 'H'))
        exclusions.for_tier = lambda tier, fresh=False: _Excl(())
        HS.excluded_in_unit = lambda *a, **k: ({}, [])

        def src():
            return HS.tilefill_source(out, '18h', 'Full', w, {}, 'work')
        hybrid_record(test_strong_sources=passed)
        CFG.hybrid_unit.REFUSED_INSTALLED.pop(('18h', 'Full', pw), None)
        assert f'unit full.18h_Full_{pw} ended refused' in _raises(Refusal, src)            # no ruling: refused
        CFG.hybrid_unit.REFUSED_INSTALLED[('18h', 'Full', pw)] = 'quarantine'
        assert 'ended refused' in _raises(Refusal, src)                                     # quarantine: the cell has no map
        CFG.hybrid_unit.REFUSED_INSTALLED[('18h', 'Full', pw)] = 'keep'
        for judged in ({}, dict(test_strong_sources=dict(passed, max_of_limit=2 * pairs.MAX_FLUX))):          # not judged, or by another limit
            hybrid_record(**judged)
            assert 'strong sources not judged' in _raises(TF.TilefillRefusal, src)
        hybrid_record(test_strong_sources=passed)
        old_product = dict(prods['product'])
        os.makedirs(os.path.join(d, 'another_run'))
        prods['product'] = dict(old_product, path=_fits(os.path.join(d, 'another_run', 'a.fits')))                 # a record copied from another run
        hybrid_record(test_strong_sources=passed)
        assert 'not beside the hybrid record' in _raises(TF.TilefillRefusal, src)
        prods['product'] = old_product
        hybrid_record(test_strong_sources=passed)
        s = src()                                                                             # keep: the installed map
        assert s['pb_how'] == mp and mp in s['reads'] and float(s['pb'].max()) == 0.5 and s['source'] == 'work', s
        rec(pw, 'error')                                                                      # the writer unfinished: refused
        assert 'ended error' in _raises(Refusal, src)
        rec(pw, 'refused')
        os.remove(mp)                                                                         # no installed map: refused
        assert 'missing' in _raises(Refusal, src)
    finally:
        setattr(CFG.hybrid, 'ARCHIVE_HYBRID', old[0])
        CFG.hybrid_unit.REFUSED_INSTALLED.clear(); CFG.hybrid_unit.REFUSED_INSTALLED.update(old[1])
        exclusions.for_tier, HS.excluded_in_unit = old[2], old[3]
        shutil.rmtree(d, ignore_errors=True)


class _Excl:
    path = None

    def __init__(self, bad):
        self.bad = set(bad)

    def excluded_constituents(self, lst, scope, dates):
        return sorted(x for x in dates if x in self.bad)


def _source(d, out, rows, mode, excluded=(), plan_only=False, runs=('R1',)):
    """tilefill_source with hybrid.ARCHIVE_HYBRID and hybrid.LSRECON_RUNS pointed at the test tree d and a stub exclusion read
    (`excluded` = the dates it excludes), all restored after the call."""
    from exopipe.phase3.core import exclusions
    old = (CFG.hybrid.ARCHIVE_HYBRID, CFG.hybrid.LSRECON_RUNS, exclusions.for_tier)
    setattr(CFG.hybrid, 'ARCHIVE_HYBRID', os.path.join(d, 'H'))
    setattr(CFG.hybrid, 'LSRECON_RUNS', {k: os.path.join(d, k) for k in runs})
    exclusions.for_tier = lambda tier, fresh=False: _Excl(excluded)
    try:
        return HS.tilefill_source(out, '18h', '46MHz', 'R075', rows, mode, plan_only=plan_only)
    finally:
        setattr(CFG.hybrid, 'ARCHIVE_HYBRID', old[0]); setattr(CFG.hybrid, 'LSRECON_RUNS', old[1]); exclusions.for_tier = old[2]


def test_field_reuse():
    """The band field is made once per --out and reused while its record passed and its inputs and file are unchanged; a changed
    filled mosaic remakes it; a changed unfilled mosaic refuses (HG13) and records FAIL; no temporary file is left."""
    d = _tmp('tf_fld_')
    calls = []

    def fake(unf, fil, out):
        calls.append(out)
        _fits(out, data=np.full((4, 4), len(calls), np.float32))
        return dict(out=out, out_md5=_md5f(out), filled=fil, filled_md5=_md5f(fil), unfilled=unf, unfilled_md5=_md5f(unf), s=1.0,
                    donor_mhz=50, result='PASS')
    old = (HS.mosaic_pair, TF.band_increment)
    try:
        fil, unf = _fits(os.path.join(d, 'F.fits')), _fits(os.path.join(d, 'U.fits'))
        rows = {unf: _md5f(unf)}
        HS.mosaic_pair = lambda scope, w, T: (fil, unf)
        TF.band_increment = fake
        out = os.path.join(d, 'w')
        HS._FIELDS.clear()
        r1 = HS.tilefill_field(out, '46MHz', 'R075', rows)
        fd = os.path.join(out, '_tilefill_fields')
        assert r1['result'] == 'PASS' and r1['out'] == os.path.join(fd, 'field_46MHz_R075.fits') and len(calls) == 1, r1
        assert sorted(os.listdir(fd)) == ['field_46MHz_R075.fits', 'field_46MHz_R075.json'], os.listdir(fd)
        HS._FIELDS.clear()
        assert HS.tilefill_field(out, '46MHz', 'R075', rows)['out_md5'] == r1['out_md5'] and len(calls) == 1      # reused
        with open(fil, 'ab') as f:
            f.write(b'\0' * 2880)
        HS._FIELDS.clear()
        assert HS.tilefill_field(out, '46MHz', 'R075', rows)['result'] == 'PASS' and len(calls) == 2              # remade
        with open(unf, 'ab') as f:
            f.write(b'\0' * 2880)
        HS._FIELDS.clear()
        r4 = HS.tilefill_field(out, '46MHz', 'R075', rows)
        assert r4['result'] == 'FAIL' and 'HG13' in r4['error'] and len(calls) == 2, r4
        with open(os.path.join(fd, 'field_46MHz_R075.json')) as f:
            assert json.load(f)['result'] == 'FAIL'
        assert sorted(os.listdir(fd)) == ['field_46MHz_R075.fits', 'field_46MHz_R075.json'], os.listdir(fd)
    finally:
        HS.mosaic_pair, TF.band_increment = old
        HS._FIELDS.clear()
        shutil.rmtree(d, ignore_errors=True)


def test_field_placement_refusal():
    """Placement P4, the handler of tilefill_field: a placement refusal of the band field (core/placement: the field file could
    not be given its group) is RECORDED - the field record says FAIL with the refusal's text ('PlacementRefusal: placement: ...'),
    is cached for the scope and weighting (every unit of them refuses with it: 'the band field of <scope> <w> refused: ...') - the
    field placed before is unchanged and no temporary file is left."""
    from exopipe.phase3.core import placement as PL
    foreign = next((g for g in (0, 1, 2, 3, 4, 65534) if g not in os.getgroups() and g != os.getegid()), None)
    if os.geteuid() == 0 or foreign is None:
        print('  UNTESTED (placement refusal of the band field): running as root or a member of every candidate group')
        return
    d = _tmp('tf_fpr_')
    calls = []

    def fake(unf, fil, out):
        calls.append(out)
        _fits(out, data=np.full((4, 4), len(calls), np.float32))
        return dict(out=out, out_md5=_md5f(out), filled=fil, filled_md5=_md5f(fil), unfilled=unf, unfilled_md5=_md5f(unf), s=1.0,
                    donor_mhz=50, result='PASS')
    old = (HS.mosaic_pair, TF.band_increment, PL.target_attrs)
    try:
        fil, unf = _fits(os.path.join(d, 'F.fits')), _fits(os.path.join(d, 'U.fits'))
        rows = {unf: _md5f(unf)}
        HS.mosaic_pair = lambda scope, w, T: (fil, unf)
        TF.band_increment = fake
        out = os.path.join(d, 'w')
        HS._FIELDS.clear()
        r1 = HS.tilefill_field(out, '46MHz', 'R075', rows)
        fd = os.path.join(out, '_tilefill_fields')
        field = os.path.join(fd, 'field_46MHz_R075.fits')
        assert r1['result'] == 'PASS' and r1['out'] == field, r1
        before = _md5f(field)
        with open(fil, 'ab') as f:                       # the filled mosaic changed: the field is made again ...
            f.write(b'\0' * 2880)
        real = PL.target_attrs                           # ... and its placement refused (a group gh is not in)
        PL.target_attrs = lambda dst, like=None: dict(real(dst, like), gid=foreign) if dst == field else real(dst, like)
        HS._FIELDS.clear()
        r2 = HS.tilefill_field(out, '46MHz', 'R075', rows)
        PL.target_attrs = real
        assert len(calls) == 2 and r2['result'] == 'FAIL' and r2['error'].startswith('PlacementRefusal: placement:'), r2
        assert field in r2['error'], r2
        with open(os.path.join(fd, 'field_46MHz_R075.json')) as f:
            assert json.load(f) == r2
        assert HS.tilefill_field(out, '46MHz', 'R075', rows) is r2 and len(calls) == 2      # cached: every unit reads the FAIL
        assert _md5f(field) == before, 'the field placed before changed'
        assert sorted(os.listdir(fd)) == ['field_46MHz_R075.fits', 'field_46MHz_R075.json'], os.listdir(fd)
    finally:
        HS.mosaic_pair, TF.band_increment, PL.target_attrs = old
        HS._FIELDS.clear()
        shutil.rmtree(d, ignore_errors=True)


def test_field_failure_removes_temporary():
    """Placement P4 fix round, tilefill_field: a band_increment that fails after it began writing the field's temporary file
    (here a KeyError) leaves no temporary file beside the field; the field record says FAIL with the error and is cached. The
    same for an HG13 refusal (the unfilled mosaic changed while it was read)."""
    d = _tmp('tf_ffr_')

    def partial(exc):
        def band_increment(unf, fil, out):
            _fits(out, data=np.zeros((4, 4), np.float32))           # the temporary field file exists ...
            raise exc                                                # ... when the writer fails
        return band_increment

    def changed(unf, fil, out):
        _fits(out)                                                   # written, then the unfilled md5 does not match: HG13
        return dict(unfilled_md5='0' * 32)
    old = (HS.mosaic_pair, TF.band_increment)
    try:
        fil, unf = _fits(os.path.join(d, 'F.fits')), _fits(os.path.join(d, 'U.fits'))
        rows = {unf: _md5f(unf)}
        HS.mosaic_pair = lambda scope, w, T: (fil, unf)
        for i, (fn, want) in enumerate(((partial(KeyError('BMAJ')), "KeyError: 'BMAJ'"),
                                        (changed, 'HG13'))):
            TF.band_increment = fn
            out = os.path.join(d, f'w{i}')
            HS._FIELDS.clear()
            r = HS.tilefill_field(out, '46MHz', 'R075', rows)
            fd = os.path.join(out, '_tilefill_fields')
            assert r['result'] == 'FAIL' and want in r['error'], r
            assert sorted(os.listdir(fd)) == ['field_46MHz_R075.json'], os.listdir(fd)    # no '.field_*' temporary, no field
            with open(os.path.join(fd, 'field_46MHz_R075.json')) as f:
                assert json.load(f) == r
            assert HS.tilefill_field(out, '46MHz', 'R075', rows) is r                    # cached
    finally:
        HS.mosaic_pair, TF.band_increment = old
        HS._FIELDS.clear()
        shutil.rmtree(d, ignore_errors=True)


def test_excluded_in_unit():
    """Exclusion of a hybrid unit: a subband unit by its nights; a wideband or Full unit per member, from the member stack records
    (a night excluded in one member is absent from that member only); a member without a stack record refuses."""
    d = _tmp('tf_exc_')
    try:
        def stack(b, dates, dirty=()):
            p = os.path.join(d, f'13h_{b}', 'R075_stack.json')
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'w') as f:
                json.dump(dict(nights=[dict(date=x) for x in dates], dirty_nights_dropped=list(dirty)), f)
        ex = _Excl(('2025-05-07',))
        bad, reads = HS.excluded_in_unit(ex, d, '13h', '50MHz', 'R075', ['2025-05-06', '2025-05-07'])
        assert bad == {'50MHz': ['2025-05-07']} and reads == [], bad
        for b in CFG.hybrid.WIDEBAND_MEMBERS['Green']:
            stack(b, ['2025-05-06'] if b == '50MHz' else ['2025-05-06', '2025-05-07'])
        ex = _ExclBy({('50MHz', '2025-05-07')})
        bad, reads = HS.excluded_in_unit(ex, d, '13h', 'Green', 'R075', ['2025-05-06', '2025-05-07'])
        assert bad == {} and len(reads) == 5, (bad, reads)              # the night held only by members that admit it
        stack('50MHz', ['2025-05-06', '2025-05-07'])
        assert HS.excluded_in_unit(ex, d, '13h', 'Green', 'R075', [])[0] == {'50MHz': ['2025-05-07']}
        stack('50MHz', ['2025-05-06', '2025-05-07'], dirty=['2025-05-07'])  # dropped as dirty by the stack: not admitted
        assert HS.excluded_in_unit(ex, d, '13h', 'Green', 'R075', [])[0] == {}
        assert 'no stack record' in _raises(TF.TilefillRefusal, HS.excluded_in_unit, ex, d, '13h', 'Full', 'R075', [])   # Red, Blue
    finally:
        shutil.rmtree(d, ignore_errors=True)


class _ExclBy(_Excl):
    """Excludes the (subband, date) pairs given."""
    def excluded_constituents(self, lst, scope, dates):
        return sorted(x for x in dates if (scope, x) in self.bad)


def _md5f(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def _mosaic(path, tpfill):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    t = fits.BinTableHDU.from_columns([fits.Column(name='SIGNAL', format='E', array=np.zeros(12, np.float32))])
    if tpfill:
        t.header['TPFILL'] = True
    fits.HDUList([fits.PrimaryHDU(), t]).writeto(path, overwrite=True)


def test_mosaic_pair():
    d = _tmp('tf_mos_')
    try:
        mos, q13, q11 = (os.path.join(d, x) for x in ('MOS', 'Q13', 'Q11'))
        T = types.SimpleNamespace(FILLED_MOSAIC_RUN=mos, UNFILLED_MOSAIC_RUNS=(q13, q11), FILLED_MOSAIC_GLOB=CFG.hybrid_tilefill.FILLED_MOSAIC_GLOB)
        rel = 'Green/I/healpix/Green_I_deep_Taper_Robust-0.75_pbcorr_coadd_lsrecon_mosaic_jysr_feather_lsfill_allsky_20241218-20260419_N024.fits'
        assert 'filled Jy/sr mosaics' in _raises(TF.TilefillRefusal, HS.mosaic_pair, 'Green', 'R075', T)
        _mosaic(os.path.join(mos, rel), True)
        assert 'no unfilled twin' in _raises(TF.TilefillRefusal, HS.mosaic_pair, 'Green', 'R075', T)
        _mosaic(os.path.join(q11, rel), False)
        assert HS.mosaic_pair('Green', 'R075', T) == (os.path.join(mos, rel), os.path.join(q11, rel))
        _mosaic(os.path.join(q13, rel), False)                              # the lost-sky twin comes first
        assert HS.mosaic_pair('Green', 'R075', T)[1] == os.path.join(q13, rel)
        _mosaic(os.path.join(q13, rel), True)                               # a twin that is itself filled
        assert 'TPFILL' in _raises(TF.TilefillRefusal, HS.mosaic_pair, 'Green', 'R075', T)
        _mosaic(os.path.join(mos, rel.replace('N024', 'N023')), True)       # two filled maps
        assert '2 filled' in _raises(TF.TilefillRefusal, HS.mosaic_pair, 'Green', 'R075', T)
    finally:
        shutil.rmtree(d, ignore_errors=True)


if __name__ == '__main__':
    n = 0
    for k, f in sorted(globals().items()):
        if k.startswith('test_') and callable(f):
            f(); n += 1
            print(f'ok {k}', flush=True)
    print(f'{n} passed')
