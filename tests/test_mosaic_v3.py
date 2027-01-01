#!/usr/bin/env python3
"""The hybrid route, pull request PR-6b (plan/specs/hybrid.md section 4): `exopipe3 mosaic --generation v3`, the FEATHER3 mosaics
(lib/mosaic/v3.py, tests_v3.py; band_products product Vclean).

Data-free (CI; the engine, the PB derivation and the renderer are stand-ins - their arithmetic is production's, proven by the cluster
parity below):
  1. config: the input patterns equal production's globs (STG Vclean, S2B), the variants, products and default striation choice;
  2. names: every map and render name of a Blue job equals production's FEATHER3 file name; the engine's link names and weighting map
     per job (coadd_jysr._paths: Stokes V takes the Robust 0 map);
  3. job selection: plain, then striation-corrected (the selection's pairs only), then Vclean; --striation with / without / both;
     --variants; unknown scope, product, variant, striation or stage refused;
  4. the plain stage: the weighting maps derived per LST from the robust's Taper master, with production's header (STG); a plan
     refusal and a failed derivation refuse; the tile list tests pass, and fail on 23 tiles and on a changed weighting map;
  5. the striation-corrected and Stokes V stages: the selected LSTs (all for Stokes V) take the archived master, the others the plain
     one, the weighting maps are the plain job's (Stokes V under mosaic_v3.VCLEAN_WEIGHTING 'production', parity runs); a missing
     corrected master, a master with an excluded night, and a missing plain stage refuse. Stokes V under 'own' (the 2026-11-18
     ruling, the default): each map derived from the V master itself, no Stokes I stage read; a map of other nights than the
     tile's or one not derivable refuses; HG13 re-resolves the V masters only;
  6. the co-add: the engine is called per domain on a link tree under its own names with the job's tag and product; outputs placed
     with their md5s; a MISSING tile refuses, a guard skip is recorded (mosaic.TILE_GUARD_ACTION skip-and-record) or refuses
     ('refuse'); the render is called with the job's product and tag and refuses on another tile list;
  7. the CLI: --generation v3 needs --out; v3 refuses --lsts, --weightings, --workers 2; --striation refuses in v2 and v5.
With healpy (the cluster): band_products renders a Stokes V map under production's name with its own PSF map's beam.
Cluster parity (not here): Blue (plain Taper R-0.75 and R0, striation-corrected Taper R-0.75, Stokes V) against lwacalim09's FEATHER3
working tree: weighting maps whole-file md5, HEALPix maps and renders data md5.
Run: python tests/test_mosaic_v3.py   (or under pytest)
"""
import contextlib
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
from exopipe.phase3.core import exclusions, record, validate  # noqa: E402
from exopipe.phase3.lib.masters import pb_apply  # noqa: E402
from exopipe.phase3.lib.mosaic import gen_common as GC  # noqa: E402
from exopipe.phase3.lib.mosaic import tests_v3 as T3  # noqa: E402
from exopipe.phase3.lib.mosaic import v3  # noqa: E402
from exopipe.phase3.lib.mosaic import tests as MT  # noqa: E402

LSTS = [f'{h:02d}h' for h in range(24)]
J_R075, J_R0 = v3.Job('I', 'Taper_R075'), v3.Job('I', 'Taper_R0')
J_SSUB, J_V = v3.Job('I', 'Taper_R075', ssub=True), v3.Job('Vclean', 'Taper_R0')


def _tmp(prefix):
    return tempfile.mkdtemp(prefix=f'exopipe3_v3_{prefix}', dir=os.environ.get('TMPDIR') or None)


def _md5f(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def _raises(exc, fn, *a, **k):
    try:
        fn(*a, **k)
    except exc as e:
        return str(e)
    raise AssertionError(f'{fn.__name__} did not raise {exc.__name__}')


def _img(path, nights=('2025-08-09', '2025-10-29'), data=None, **cards):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    h = fits.Header()
    for k, v in dict(PBCORR=True, BMAJ=0.1, BMIN=0.09, RESTFRQ=7.5e7, PBMODEL='m', PBCHROM='c', PBRESID='r',
                     CRVAL1=10.0, CDELT1=-0.03, RADESYS='FK5').items():
        h[k] = v
    for k, v in cards.items():
        if v is None:
            h.remove(k, ignore_missing=True)
        else:
            h[k] = v
    for n in nights:
        h.add_history(f'COADD constituent {n}')
    fits.PrimaryHDU(np.ones((4, 4), np.float32) if data is None else data, header=h).writeto(path, overwrite=True)
    return path


def _hpx_cards(npix):
    """The HEALPix cards of the pipeline's map writers (coadd_jysr 257, tilefill 141, caveat 120, pkcorr 241); NSIDE and INDXSCHM
    when the pixel count is a full sky. The header validator checks a HEALPix map on its HDU 1 table (decision C-08)."""
    c = dict(PIXTYPE='HEALPIX', ORDERING='RING', COORDSYS='C')
    k = int(round((npix / 12.0) ** 0.5))
    if k > 0 and 12 * k * k == npix:
        c.update(NSIDE=k, INDXSCHM='IMPLICIT')
    return c


def _hpx(path, sig, **cards1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    hdu = fits.BinTableHDU.from_columns([fits.Column(name='SIGNAL', format='E', array=np.asarray(sig, np.float32))])
    for k, v in dict(_hpx_cards(len(hdu.data)), **cards1).items():
        hdu.header[k] = v
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
    return path


@contextlib.contextmanager
def _patched(*triples):
    old = [(o, a, getattr(o, a)) for o, a, _v in triples]
    for o, a, val in triples:
        setattr(o, a, val)
    try:
        yield
    finally:
        for o, a, val in old:
            setattr(o, a, val)


def _pinned_union(par):
    """(section, key, value) pinning the scratch parent union `par`: its MANIFEST.md5 written now, its md5 the one pin of the digest
    gate (core/manifest.verify_union)."""
    from exopipe.phase3.core import manifest as MFS
    return (CFG.paths, 'PARENT_UNION_MANIFEST_MD5', {'test-union': MFS.write_manifest(par, os.path.join(par, MFS.MANIFEST))[1]})


@contextlib.contextmanager
def _fake_module(name, mod):
    pkg, _, attr = name.rpartition('.')
    pm = sys.modules[pkg]
    had_m, old_m = name in sys.modules, sys.modules.get(name)
    had_a, old_a = hasattr(pm, attr), getattr(pm, attr, None)
    sys.modules[name] = mod
    setattr(pm, attr, mod)
    try:
        yield mod
    finally:
        if had_m:
            sys.modules[name] = old_m
        else:
            sys.modules.pop(name, None)
        if had_a:
            setattr(pm, attr, old_a)
        else:
            delattr(pm, attr)


@contextlib.contextmanager
def _no_content_tests():
    with _patched((validate, 'run', lambda cls, path, **ctx: [])):
        yield


def _args(**k):
    a = dict(scopes=None, products=None, variants=None, striation=None, stages=None, from_stage=None, until_stage=None, work=None)
    a.update(k)
    return types.SimpleNamespace(**a)


class _Ex:
    def __init__(self, bad=()):
        self.bad = set(bad)

    def excluded_constituents(self, lst, scope, dates):
        return sorted(d for d in dates if (lst, d) in self.bad)


_REAL_LOAD = exclusions.load


def _unit(out, st, fn, scope, job, *a):
    """One unit; data_decisions is a stand-in excluding nothing unless the caller patched exclusions.load (never the site's)."""
    run = record.Run('mosaic', ['test'], out, CFG)
    ex = (_patched((exclusions, 'load', lambda *a_, **k: _Ex())) if exclusions.load is _REAL_LOAD else contextlib.nullcontext())
    with ex, run.unit(v3.unit_name(st, scope, job), stage=st, scope=scope, job=job.label) as u:
        fn(u, scope, job, out, *a)
    return u


# ---- 1. config --------------------------------------------------------------------------------------------------------------------

def test_config_equals_production():
    C = CFG.mosaic_v3
    # STG 'Vclean': f'{band}_V_deep_Taper_Robust+0.0_vclean_*pbcorr_dewarped_aligned_coadd_LST{lst}_*.fits'
    assert C.VCLEAN_PATTERN.format(scope='Blue', lst='04h') == 'Blue_V_deep_Taper_Robust+0.0_vclean_*pbcorr_dewarped_aligned_coadd_LST04h_*.fits'
    # S2B: f'{band}_I_deep_{LONG[variant]}_shflux*_pbcorr_dewarped_aligned_coadd_ssub-rst8_LST{lst}_*.fits'
    assert C.SSUB_PATTERN.format(scope='78MHz', var='Taper_Robust-0.75', tag=CFG.masters_striation.TAG, lst='15h') == \
        '78MHz_I_deep_Taper_Robust-0.75_shflux*_pbcorr_dewarped_aligned_coadd_ssub-rst8_LST15h_*.fits'
    assert C.VARIANTS == ('Taper_R075', 'Taper_R0') and C.PRODUCTS == ('I', 'Vclean') and C.VCLEAN_VARIANT == 'Taper_R0'
    assert C.STRIATION == 'both' and C.REQUIRE_N_LSTS == 24 and len(C.SCOPES) == 19 and set(C.RENDER_SCOPES) == set(C.SCOPES)
    assert {CFG.mosaic.VARIANT_TOKENS[v] for v in C.VARIANTS} == {'Taper_Robust-0.75', 'Taper_Robust+0.0'}


# ---- 2. names ---------------------------------------------------------------------------------------------------------------------

# lwacalim09:/fast/gh/main/phase3/mosaic_v3/{healpix,renders} (the FEATHER3 working tree), Blue
PROD_NAMES = {
    J_R075: ['healpix_I_deep_Taper_R075_Blue_jysr_nside2048.fits', 'healpix_PSF_I_deep_Taper_R075_Blue_nside2048.fits',
             'healpix_I_deep_Taper_R075_Blue_jybeam_nside2048.fits', 'healpix_PBeff_I_deep_Taper_R075_Blue_nside2048.fits',
             'Blue_Taper_R075_jysr_Mollweide.fits', 'Blue_Taper_R075_jysr_RADec.fits', 'Blue_Taper_R075_jybeam_Mollweide.fits',
             'Blue_Taper_R075_jybeam_RADec.fits'],
    J_SSUB: ['healpix_I_deep_Taper_R075_Blue_ssub-rst8_jysr_nside2048.fits', 'healpix_PSF_I_deep_Taper_R075_Blue_ssub-rst8_nside2048.fits',
             'healpix_I_deep_Taper_R075_Blue_ssub-rst8_jybeam_nside2048.fits', 'healpix_PBeff_I_deep_Taper_R075_Blue_ssub-rst8_nside2048.fits',
             'Blue_Taper_R075_ssub-rst8_jysr_Mollweide.fits', 'Blue_Taper_R075_ssub-rst8_jysr_RADec.fits',
             'Blue_Taper_R075_ssub-rst8_jybeam_Mollweide.fits', 'Blue_Taper_R075_ssub-rst8_jybeam_RADec.fits'],
    J_V: ['healpix_V_deep_Taper_R0_clean_Blue_jysr_nside2048.fits', 'healpix_PSF_V_deep_Taper_R0_clean_Blue_nside2048.fits',
          'healpix_V_deep_Taper_R0_clean_Blue_jybeam_nside2048.fits', 'healpix_PBeff_V_deep_Taper_R0_clean_Blue_nside2048.fits',
          'Blue_V_deep_Taper_R0_clean_jysr_Mollweide.fits', 'Blue_V_deep_Taper_R0_clean_jysr_RADec.fits',
          'Blue_V_deep_Taper_R0_clean_jybeam_Mollweide.fits', 'Blue_V_deep_Taper_R0_clean_jybeam_RADec.fits']}


def test_names_equal_production():
    for job, want in PROD_NAMES.items():
        got = [os.path.basename(p) for st in ('coadd', 'render') for p, _c in v3.outputs_of(st, '/o', 'Blue', job)]
        assert got == want, (job, got)
    assert (J_R075.engine_name('Blue'), J_V.engine_name('Blue')) == ('I_deep_Taper_R075_pbcorr_Blue.fits',
                                                                     'V_deep_Taper_R0_clean_pbcorr_Blue.fits')
    assert (J_R075.robust, J_SSUB.robust, J_R0.robust, J_V.robust) == ('R075', 'R075', 'R0', 'R0')
    assert (J_SSUB.pb_job(), J_V.pb_job(), J_R0.pb_job()) == (J_R075, J_R0, J_R0)
    st = v3.outputs_of('stage', '/o', 'Blue', J_R075)
    assert st[0] == ('/o/Blue_I_Taper_R075/stage/tiles.json', 'mosaic_v3_tiles') and len(st) == 25
    # PKCORR: production's names (lwacalim09 mosaic_v3/healpix/), Stokes I only
    for job, tag in ((J_R075, ''), (J_SSUB, '_ssub-rst8')):
        assert [os.path.basename(p) for p, _c in v3.outputs_of('pkcorr', '/o', 'Blue', job)] == [
            f'healpix_PKCORR_I_deep_Taper_R075_Blue{tag}_nside2048.fits', f'peak_corr_curve_Taper_R075_Blue{tag}.csv',
            f'peak_recovery_Taper_R075_Blue{tag}.csv', f'pkcorr_Taper_R075_Blue{tag}.json']
    assert 'no PKCORR' in _raises(ValueError, v3.outputs_of, 'pkcorr', '/o', 'Blue', J_V)
    assert v3.outputs_of('content', '/o', 'Blue', J_SSUB) == [
        ('/o/Blue_I_Taper_R075_ssub-rst8/content/content_I_deep_Taper_R075_Blue_ssub-rst8.json', 'mosaic_content_report')]
    assert v3.outputs_of('content', '/o', 'Blue', J_V) == [
        ('/o/Blue_Vclean/content/content_V_deep_Taper_R0_clean_Blue.json', 'mosaic_content_random_report')]
    assert st[5] == ('/o/Blue_I_Taper_R075/stage/pb/04h/PB_deep_R075_Blue.fits', 'mosaic_weight_pb')
    sv = v3.outputs_of('stage', '/o', 'Blue', J_V)               # Stokes V weighted by its own nights (the ruling): its own maps
    assert sv[0] == ('/o/Blue_Vclean/stage/tiles.json', 'mosaic_v3_tiles') and len(sv) == 25
    assert sv[5] == ('/o/Blue_Vclean/stage/pb/04h/PB_deep_Blue.fits', 'mosaic_weight_pb')
    with _patched((CFG.mosaic_v3, 'VCLEAN_WEIGHTING', 'production')):                  # parity runs: the plain job's maps
        assert v3.outputs_of('stage', '/o', 'Blue', J_V) == [('/o/Blue_Vclean/stage/tiles.json', 'mosaic_v3_tiles')]
    with _patched((CFG.mosaic_v3, 'VCLEAN_WEIGHTING', 'mixed')):
        assert "'own' or 'production'" in _raises(ValueError, v3.paths, '/o', 'Blue', J_V)
    assert CFG.mosaic_v3.VCLEAN_WEIGHTING == 'own' and CFG.ruled('mosaic_v3.VCLEAN_WEIGHTING') == (
        'R-GREGG-20261118-VCLEAN-WEIGHTING-OWN-NIGHTS-AT-NEXT-REBUILD',)
    assert v3.unit_name('coadd', 'Blue', J_SSUB) == 'v3-coadd.Blue_I_Taper_R075_ssub-rst8'
    _raises(ValueError, v3.Job, 'Vclean', 'Taper_R0', ssub=True)
    _raises(ValueError, v3.Job, 'Q', 'Taper_R0')


# ---- 3. job selection -------------------------------------------------------------------------------------------------------------

SEL = {('04h', 'Blue'): ['Taper_R075'], ('13h', 'Blue'): ['Taper_R075'], ('15h', '78MHz'): ['Taper_R0', 'Taper_R075']}


def test_select_units():
    u = v3.select_units(_args(scopes='Blue'), SEL)
    jobs = []
    for _s, _sc, j in u:
        if j not in jobs:
            jobs.append(j)
    assert jobs == [J_R075, J_R0, J_SSUB, J_V], jobs                    # the default leaves the run-wide tables unit out
    assert v3.STAGES == ('stage', 'coadd', 'pkcorr', 'render', 'content', 'conform', 'tables')
    assert [s for s, _sc, j in u if j == J_V] == ['stage', 'coadd', 'render', 'content', 'conform']   # no PKCORR for Stokes V
    assert [s for s, _sc, j in u if j == J_SSUB] == list(v3.STAGES[:-1])
    # the conform units of a scope follow every other stage of its jobs, the Stokes V job's first (its record holds THERMNOI)
    assert [(s, j) for s, _sc, j in u][-4:] == [('conform', J_V), ('conform', J_R075), ('conform', J_R0), ('conform', J_SSUB)]
    assert [(s, sc) for s, sc, _j in v3.select_units(_args(scopes='Blue,Red', products='Vclean', stages='content,conform'), SEL)] \
        == [('content', 'Blue'), ('conform', 'Blue'), ('content', 'Red'), ('conform', 'Red')]
    assert v3.select_units(_args(scopes='Blue', stages='tables'), SEL) == [('tables', None, None)]
    for kw in (dict(stages='conform,tables'), dict(from_stage='conform'), dict(until_stage='tables')):   # tables runs alone
        assert 'the tables stage runs alone' in _raises(ValueError, v3.select_units, _args(scopes='Blue', **kw), SEL), kw
    assert v3.select_units(_args(scopes='Blue', products='Vclean', stages='pkcorr'), SEL) == []
    assert not v3.has_stage(v3.Job('Vclean', 'Taper_R0'), 'pkcorr') and v3.has_stage(v3.Job('Vclean', 'Taper_R0'), 'content')
    assert v3.has_stage(v3.Job('I', 'Taper_R075'), 'pkcorr')
    assert [j for _s, _sc, j in v3.select_units(_args(scopes='78MHz', striation='with', products='I', stages='stage'), SEL)] == \
        [v3.Job('I', 'Taper_R075', ssub=True), v3.Job('I', 'Taper_R0', ssub=True)]
    assert [j for _s, _sc, j in v3.select_units(_args(scopes='Red', stages='coadd'), SEL)] == [v3.Job('I', 'Taper_R075'),
                                                                                                v3.Job('I', 'Taper_R0'), J_V]
    assert [j for _s, _sc, j in v3.select_units(_args(scopes='Blue', striation='without', variants='Taper_R0', stages='stage'), SEL)] \
        == [J_R0, J_V]
    assert [(s, j) for s, _sc, j in v3.select_units(_args(scopes='Blue', products='Vclean', from_stage='coadd', until_stage='content'),
                                                    SEL)] == [('coadd', J_V), ('render', J_V), ('content', J_V)]
    for k, val, msg in (('scopes', 'Purple', '--scopes'), ('products', 'Q', '--products'), ('variants', 'NoTaper_R0', '--variants'),
                        ('striation', 'maybe', '--striation'), ('stages', 'caveat', 'unknown v3 stage')):
        assert msg in _raises(ValueError, v3.select_units, _args(**{k: val}), SEL), k
    assert v3.selected_lsts(SEL, 'Blue', 'Taper_R075') == ['04h', '13h'] and v3.selected_lsts(SEL, 'Blue', 'Taper_R0') == []
    # a substituted job's stage needs its plain job's stage, in this run or done in --out (refused before any unit)
    d = _tmp('dep_')
    try:
        assert v3.missing_plain_stages(v3.select_units(_args(scopes='Blue', products='Vclean'), SEL), d) == []   # own nights
        need = v3.missing_plain_stages(v3.select_units(_args(scopes='Blue', variants='Taper_R075', striation='with'), SEL), d)
        assert [x.split(' needs')[0] for x in need] == ['Blue I_Taper_R075_ssub-rst8'], need
        with _patched((CFG.mosaic_v3, 'VCLEAN_WEIGHTING', 'production')):             # parity: Stokes V reads the plain job's maps
            need = v3.missing_plain_stages(v3.select_units(_args(scopes='Blue', products='Vclean'), SEL), d)
            assert len(need) == 1 and 'Blue Vclean needs the done stage of Blue I_Taper_R0' in need[0], need
            need = v3.missing_plain_stages(v3.select_units(_args(scopes='Blue', variants='Taper_R075', striation='with'), SEL), d)
            assert [x.split(' needs')[0] for x in need] == ['Blue I_Taper_R075_ssub-rst8', 'Blue Vclean'], need
        assert v3.missing_plain_stages(v3.select_units(_args(scopes='Blue'), SEL), d) == []
        assert v3.missing_plain_stages(v3.select_units(_args(scopes='Blue', products='Vclean', stages='coadd'), SEL), d) == []
        assert v3.choices(_args(scopes='Blue', products='Vclean')) == (['Blue'], ['Vclean'], list(CFG.mosaic_v3.VARIANTS), 'both')
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 4. the plain stage -----------------------------------------------------------------------------------------------------------

def _plan(masters, refusals=()):
    tiles = {lst: {'master': p, 'hdr': {'dates': ['2025-08-09', '2025-10-29'], 'BMAJ': 0.1, 'BMIN': 0.09}} for lst, p in masters.items()}
    return types.SimpleNamespace(refusals=list(refusals), tiles=tiles, masters=dict(masters),
                                 admitted=sorted(f'{l}:{d}' for l in masters for d in ('2025-08-09', '2025-10-29')))


def _time_cards(i):
    from astropy.time import Time
    t0 = 60662.0 + 10 * i
    return {'MJD-OBS': t0, 'MJD-MID': t0 + 5, 'DATE-END': Time(t0 + 10 + i, format='mjd').isot, 'INTTIME': 1000.0 + i, 'GITTAG': f'g{i}'}


def _noise(seed):
    return np.random.default_rng(seed).normal(0, 1, (12, 12)).astype(np.float32)


def _masters(d, job, scope='Blue', big=False):
    """The 24 archived masters of a plain job; big: 12 x 12 noise images with the time cards a conform reads."""
    tok = CFG.mosaic.VARIANT_TOKENS[job.variant]
    return {lst: _img(os.path.join(d, 'A', lst, scope, f'{scope}_I_deep_{tok}_shflux_pbcorr_dewarped_aligned_coadd_LST{lst}_'
                                                         f'20250809-20251029_N002.fits'),
                      **(dict(data=_noise(i), **_time_cards(i)) if big else {})) for i, lst in enumerate(LSTS)}


def _fake_pb(calls, fail=(), shape=(4, 4)):
    def wideband_pb(scope, lst, master_path, **k):
        calls.append((scope, lst, master_path))
        if lst in fail:
            raise RuntimeError('library map missing')
        return np.full(shape, 0.5, np.float32), {'used_dates': ['2025-08-09', '2025-10-29'], 'chromatic': 'bs-sqbp-v1',
                                                  'residual_pb': 'residual_pb_v2-perband'}
    return wideband_pb


BESIDE = (CFG.mosaic_v3, 'SSUB_FOLDER', '{run}/{lst}/{scope}')          # the striation-corrected masters beside the ones they replace


def _stage_plain(d, out, job, fail=(), refusals=(), big=False):
    ms = _masters(d, job, big=big)
    calls = []
    with _patched((v3, 'plan_plain', lambda scope, j: _plan(ms, refusals)),
                  (pb_apply, 'wideband_pb', _fake_pb(calls, fail, (12, 12) if big else (4, 4)))):
        u = _unit(out, 'stage', v3.stage_unit, 'Blue', job, {})
    return u, ms, calls


def test_plain_stage_and_tile_tests():
    d = _tmp('st_')
    try:
        out = os.path.join(d, 'out')
        u, ms, calls = _stage_plain(d, out, J_R075)
        assert u.status == 'done', (u.status, u.reason)
        assert [c[1] for c in calls] == LSTS and all(c[2] == ms[c[1]] for c in calls)
        P = v3.paths(out, 'Blue', J_R075)
        h = fits.getheader(P['pb']['04h'])
        assert (h['PBSCOPE'], h['PBROBUST'], h['PBNDATE'], h['PBCHROM'], h['PBRESID']) == ('Blue', '-0.75', 2, 'bs-sqbp-v1',
                                                                                         'residual_pb_v2-perband')
        assert h['PBFOR'] == os.path.basename(ms['04h'])[:60] and 'never divide' in str(h['COMMENT'])
        assert (h['CRVAL1'], h['CDELT1'], h['RADESYS'], h['BITPIX']) == (10.0, -0.03, 'FK5', -32)
        assert [k for k in h if k in ('CTYPE1', 'EQUINOX')] == []            # only the master's grid cards present are copied
        t = json.load(open(P['tiles']))
        assert [r['lst'] for r in t['tiles']] == LSTS and t['tiles'][4]['pb_md5'] == _md5f(P['pb']['04h'])
        assert t['tiles'][4]['pbfor'] == ms['04h'] and t['tiles'][4]['kind'] == 'plain' and t['job'] == 'I_Taper_R075'
        assert [r['passed'] for r in validate.run('mosaic_v3_tiles', P['tiles'], scope='Blue', job='I_Taper_R075')] == [True] * 3
        assert all(o['class'] in ('mosaic_v3_tiles', 'mosaic_weight_pb') for o in u.outputs) and len(u.outputs) == 25
        t2 = dict(t, tiles=t['tiles'][:23])
        json.dump(t2, open(P['tiles'], 'w'))
        assert T3.tiles_complete(P['tiles'])[0] is False
        json.dump(t, open(P['tiles'], 'w'))
        with open(P['pb']['09h'], 'ab') as f:
            f.write(b'\0' * 2880)
        assert T3.tiles_on_disk(P['tiles'])[0] is False
        u, _ms, _c = _stage_plain(d, out, J_R075, fail=('07h',))
        assert u.status == 'refused' and 'G5 07h' in u.reason and not os.path.exists(P['tiles']), (u.status, u.reason)
        u, _ms, _c = _stage_plain(d, out, J_R075, refusals=[('G1', '05h: night 2025-08-09 excluded')])
        assert u.status == 'refused' and 'G1 05h' in u.reason, u.reason
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 5. the striation-corrected and Stokes V stages ---------------------------------------------------------------------------------

def _archive(d, kind, lsts, nights=('2025-08-09', '2025-10-29'), **cards):
    out = {}
    for lst in lsts:
        if kind == 'ssub':
            n = f'Blue_I_deep_Taper_Robust-0.75_shflux_pbcorr_dewarped_aligned_coadd_ssub-rst8_LST{lst}_20250809-20251029_N002.fits'
            out[lst] = _img(os.path.join(d, 'A', lst, 'Blue', n), nights, PBMODEL=None, PBCHROM=None, PBRESID=None, **cards)
        else:
            n = f'Blue_V_deep_Taper_Robust+0.0_vclean_shflux_pbcorr_dewarped_aligned_coadd_LST{lst}_20250809-20251029_N002.fits'
            out[lst] = _img(os.path.join(d, 'A', lst, 'Blue', n), nights, **{'FLUXVER': 'fluxcorr-v3 = fluxcorr-v2 x HRSCALE', 'LEAKVER': 'iv-leakage-v5', **cards})
    return out


def test_substituted_stages():
    d = _tmp('sub_')
    try:
        out = os.path.join(d, 'out')
        sel = {('04h', 'Blue'): ['Taper_R075'], ('13h', 'Blue'): ['Taper_R075']}
        env = lambda ex=None: _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')), BESIDE,          # noqa: E731
                                       (exclusions, 'load', lambda *a, **k: ex or _Ex()))
        with env(), _no_content_tests():
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_SSUB, sel)
        assert u.status == 'refused' and 'no stage record for Blue I_Taper_R075' in u.reason, u.reason
        u, ms, _c = _stage_plain(d, out, J_R075)
        assert u.status == 'done'
        plain = json.load(open(v3.paths(out, 'Blue', J_R075)['tiles']))['tiles']
        with env():
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_SSUB, sel)
        assert u.status == 'refused' and '04h: 0 archived ssub masters' in u.reason, u.reason
        ss = _archive(d, 'ssub', ['04h', '13h'])
        with env():
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_SSUB, sel)
        assert u.status == 'done', (u.status, u.reason)
        t = json.load(open(v3.paths(out, 'Blue', J_SSUB)['tiles']))
        assert [r['kind'] for r in t['tiles']].count('ssub') == 2 and t['tiles'][4]['path'] == ss['04h']
        assert t['tiles'][4]['plain_path'] == ms['04h'] and t['tiles'][5]['path'] == ms['05h']
        assert all(r['pb'] == p['pb'] and r['pb_md5'] == p['pb_md5'] for r, p in zip(t['tiles'], plain))
        assert u.meta['n_substituted'] == 2 and t['plain_job'] == 'I_Taper_R075'
        assert [r['passed'] for r in validate.run('mosaic_v3_tiles', v3.paths(out, 'Blue', J_SSUB)['tiles'], scope='Blue',
                                                  job=J_SSUB.label)] == [True] * 3
        with env(_Ex({('13h', '2025-10-29')})):
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_SSUB, sel)
        assert u.status == 'refused' and 'G1 13h' in u.reason and '2025-10-29' in u.reason, u.reason
        _archive(d, 'ssub', ['13h'], nights=('2025-08-09',))        # made from another plain master than the one it replaces
        with env():
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_SSUB, sel)
        assert u.status == 'refused' and 'G1 13h' in u.reason and "'only_plain': ['2025-10-29']" in u.reason, u.reason
        _archive(d, 'ssub', ['13h'])
        with open(ms['04h'], 'ab') as f:                            # a substituted LST's plain master is neither read nor verified
            f.write(b'x')
        with env():
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_SSUB, sel)
        assert u.status == 'done', (u.status, u.reason)
        assert os.path.abspath(ms['04h']) not in u.inputs and os.path.abspath(ms['05h']) in u.inputs
        with open(ms['05h'], 'ab') as f:                            # a plain master that stays a tile is
            f.write(b'x')
        with env():
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_SSUB, sel)
        assert u.status == 'refused' and '05h tile' in u.reason and '04h' not in u.reason, u.reason
        # Stokes V under production's weighting (parity runs): every LST its cleaned-V master, the plain Robust 0 job's maps
        with _patched((CFG.mosaic_v3, 'VCLEAN_WEIGHTING', 'production')):
            _archive(d, 'vclean', LSTS[:23])
            with env():
                u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {})
            assert u.status == 'refused' and 'no stage record for Blue I_Taper_R0' in u.reason, u.reason
            assert _stage_plain(d, out, J_R0)[0].status == 'done'
            with env():
                u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {})
            assert u.status == 'refused' and '23h: 0 archived vclean masters' in u.reason, u.reason
            vv = _archive(d, 'vclean', ['23h'], PBCORR=False)
            with env():
                u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {})
            assert u.status == 'refused' and 'G8 23h: PBCORR False' in u.reason, u.reason
            _archive(d, 'vclean', ['23h'], nights=('2025-08-09', '2025-10-29', '2025-11-01'))   # V holds a night the I master lacks
            with env():
                u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {})
            assert u.status == 'done', (u.status, u.reason)
            t = json.load(open(v3.paths(out, 'Blue', J_V)['tiles']))
            r0 = json.load(open(v3.paths(out, 'Blue', J_R0)['tiles']))['tiles']
            assert all(r['kind'] == 'vclean' for r in t['tiles']) and t['tiles'][23]['path'] == vv['23h']
            assert all(r['pb'] == p['pb'] and os.path.basename(r['pb']) == 'PB_deep_Blue.fits' for r, p in zip(t['tiles'], r0))
            assert u.meta['nights_differ_from_weighting_master'] == {'23h': {'only_substitute': ['2025-11-01'], 'only_plain': []}}
            assert t['tiles'][23]['plain_nights'] == ['2025-08-09', '2025-10-29'] and any('23h' in n for n in u.notes)
            assert set(u.inputs).isdisjoint(os.path.abspath(r['path']) for r in r0)    # Stokes V reads no Stokes I master
            with _patched((CFG.mosaic_v3, 'REQUIRE_N_LSTS', 23)):
                assert [r['passed'] for r in validate.run('mosaic_v3_tiles', v3.paths(out, 'Blue', J_V)['tiles'], scope='Blue',
                                                          job=J_V.label)] == [True] * 3
            with open(r0[7]['pb'], 'ab') as f:                          # the weighting maps always are verified
                f.write(b'x')
            with env():
                u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {})
            assert u.status == 'refused' and '07h PB' in u.reason, u.reason
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _fake_pb_own(calls, fail=(), missing=()):
    """wideband_pb on the master's own nights: used = its constituent nights less `missing` (no QA table), as pb_apply does."""
    def wideband_pb(scope, lst, master_path, **k):
        calls.append((scope, lst, master_path))
        if lst in fail:
            raise RuntimeError('library map missing')
        nd = pb_apply.constituent_dates(master_path)
        return np.full((4, 4), 0.5, np.float32), {'used_dates': [x for x in nd if x not in missing],
                                                  'missing_dates': [x for x in nd if x in missing], 'chromatic': 'bs-sqbp-v1',
                                                  'residual_pb': 'residual_pb_v2-perband'}
    return wideband_pb


def test_vclean_own_weighting():
    """mosaic_v3.VCLEAN_WEIGHTING 'own' (R-GREGG-20261118-VCLEAN-WEIGHTING-OWN-NIGHTS-AT-NEXT-REBUILD): each cleaned Stokes V tile is
    weighted by a map derived from its own master (no Stokes I stage, master or map read); nights without a QA table drop out of
    the weights as in the plain stage and are recorded; a map that cannot be derived refuses; tiles_weighting fails a tile list
    whose maps are not its masters'; robust_card knows a Vclean map by its path; HG13 re-resolves the V masters only and refuses a
    tile list staged under the other weighting; a later stage under the other weighting leaves no stale map."""
    d = _tmp('own_')
    try:
        out = os.path.join(d, 'out')
        vv = _archive(d, 'vclean', LSTS[:23])
        vv.update(_archive(d, 'vclean', ['23h'], nights=('2025-08-09', '2025-10-29', '2025-11-01')))
        env = lambda calls, fail=(), missing=(): _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')),     # noqa: E731
                                                          (exclusions, 'load', lambda *a, **k: _Ex()),
                                                          (pb_apply, 'wideband_pb', _fake_pb_own(calls, fail, missing)))
        calls = []
        with env(calls, missing=('2025-11-01',)):
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {})
        assert u.status == 'done', (u.status, u.reason)                  # no I_Taper_R0 stage in this --out
        assert [c[1] for c in calls] == LSTS and all(c[2] == vv[c[1]] for c in calls), calls
        P = v3.paths(out, 'Blue', J_V)
        t = json.load(open(P['tiles']))
        assert t['weighting'] == 'own' and 'plain_job' not in t and u.meta['weighting'] == 'own'
        for r in t['tiles']:
            assert r['kind'] == 'vclean' and r['path'] == vv[r['lst']] and r['pbfor'] == vv[r['lst']] and r['pb'] == P['pb'][r['lst']]
            assert r['pb_md5'] == _md5f(P['pb'][r['lst']]) and 'plain_path' not in r
        assert t['tiles'][23]['nights'] == ['2025-08-09', '2025-10-29', '2025-11-01'] and t['tiles'][23]['pb_used_dates'] == 2
        assert t['tiles'][23]['pb_missing_dates'] == ['2025-11-01'] and u.meta['pb_missing_dates'] == {'23h': ['2025-11-01']}
        h = fits.getheader(P['pb']['23h'])
        assert h['PBFOR'] == os.path.basename(vv['23h'])[:60] and h['PBROBUST'] == '0' and h['PBSCOPE'] == 'Blue' and h['PBNDATE'] == 2
        assert sorted(o['path'] for o in u.outputs if o['class'] == 'mosaic_weight_pb') == sorted(P['pb'].values())
        assert [r['passed'] for r in validate.run('mosaic_v3_tiles', P['tiles'], scope='Blue', job=J_V.label)] == [True] * 3
        # robust_card: the V master is a Vclean map's master, known by the map's path; the same map outside a Vclean stage fails
        assert MT.robust_card(P['pb']['04h'], robust='R0')[0] is True
        alien = os.path.join(d, 'x', 'PB_deep_Blue.fits')
        os.makedirs(os.path.dirname(alien))
        shutil.copy(P['pb']['04h'], alien)
        assert 'is not the I_deep_Taper_Robust+0.0 master' in MT.robust_card(alien, robust='R0')[2]
        # tiles_weighting: a row whose map is not its master's, a map of another night count
        bad = dict(t, tiles=[dict(r, pbfor=vv['00h']) if r['lst'] == '05h' else r for r in t['tiles']])
        json.dump(bad, open(os.path.join(d, 'bad.json'), 'w'))
        ok, _n, msg = T3.tiles_weighting(os.path.join(d, 'bad.json'))
        assert not ok and msg.startswith("05h: weighting 'own', pbfor"), msg
        bad = dict(t, tiles=[dict(r, pb_missing_dates=[]) if r['lst'] == '23h' else r for r in t['tiles']])
        json.dump(bad, open(os.path.join(d, 'bad.json'), 'w'))
        ok, _n, msg = T3.tiles_weighting(os.path.join(d, 'bad.json'))
        assert not ok and msg.startswith('23h: map PBFOR/PBSCOPE/PBNDATE'), msg
        # HG13 re-resolves the V masters only: plan_plain is never asked; a V master gone is a difference
        boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError('plan_plain read'))                         # noqa: E731
        with _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')), (v3, 'plan_plain', boom)):
            assert v3.resolve_now('Blue', J_V, t, {}) == []
            os.rename(vv['05h'], vv['05h'] + '.away')
            probs = v3.resolve_now('Blue', J_V, t, {})
            os.rename(vv['05h'] + '.away', vv['05h'])
            assert len(probs) == 1 and 'LST 05h' in probs[0], probs
            # a tile list staged under the other weighting (or before the ruling: no 'weighting') refuses
            for tt, mode, want in ((t, 'production', "holds the 'own' Stokes V weighting maps"),
                                   ({k: v for k, v in t.items() if k != 'weighting'}, 'own', "holds the 'production' Stokes V")):
                with _patched((CFG.mosaic_v3, 'VCLEAN_WEIGHTING', mode)):
                    probs = v3.resolve_now('Blue', J_V, tt, {})
                assert len(probs) == 1 and want in probs[0] and 'rerun from --stages stage' in probs[0], probs
        # a map that cannot be derived refuses
        with env([], fail=('09h',)):
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {})
        assert u.status == 'refused' and 'G5 09h: no weighting PB' in u.reason, u.reason
        # restaged under 'production' (parity): the plain Taper R0 job's maps, and no own map stays behind
        with env([]):
            assert _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {}).status == 'done'
        assert all(os.path.exists(x) for x in P['pb'].values())
        assert _stage_plain(d, out, J_R0)[0].status == 'done'
        with env([]), _patched((CFG.mosaic_v3, 'VCLEAN_WEIGHTING', 'production')):
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {})
        assert u.status == 'done', (u.status, u.reason)
        tp = json.load(open(P['tiles']))
        assert tp['weighting'] == 'production' and tp['plain_job'] == J_R0.label and not any(os.path.exists(x) for x in P['pb'].values())
        assert all(r['pb'] == v3.paths(out, 'Blue', J_R0)['pb'][r['lst']] for r in tp['tiles'])
    finally:
        shutil.rmtree(d, ignore_errors=True)


NEW = dict(HRSCVER='hour-numbers-v1', PBRESID='pb-empirical-v1', PBCHROM=None)


def _new_cells(d, lsts=LSTS, **cards):
    """Co-adds corrected with the empirical beam, one cell folder per LST: the Taper masters of both weightings, the cleaned Stokes V
    master, the beam maps they were divided by (each of its own value) and the maps of a peak's smearing loss."""
    for i, lst in enumerate(lsts):
        cf = os.path.join(d, 'A', lst, 'Blue')
        for tok in ('I_deep_Taper_Robust-0.75', 'I_deep_Taper_Robust+0.0', 'V_deep_Taper_Robust+0.0_vclean'):
            _img(os.path.join(cf, f'Blue_{tok}_shflux_pbcorr_dewarped_aligned_coadd_LST{lst}_20250809-20251029_N002.fits'), **dict(NEW, **cards))
        for name, rob, stokes, v in (('PB_deep', '0', 'I', 0.4), ('PB_deep_R075', '-0.75', 'I', 0.5), ('PB_deep_V', '0', 'V', 0.6),
                                     ('PB_peak', '0', 'I', 0.98), ('PB_peak_R075', '-0.75', 'I', 0.97)):
            m = np.full((4, 4), v + i / 1000, np.float32)
            m[0, 0] = -0.004
            _img(os.path.join(cf, f'{name}_Blue.fits'), data=m, PBSMEAR='peak' in name,
                 PBROBUST=rob, PBSTOKES=stokes, PRODNAME=f'Blue_{name}', **dict(NEW, **cards))


def test_own_beam_maps():
    """A co-add with the empirical beam is weighted by the map it was divided by (its own robust weighting and Stokes parameter; no
    map is derived), needs no PBCHROM, and hands pkcorr the smearing loss; an old co-add without PBCHROM, a map of another image and
    tiles of two co-add versions refuse; the striation-corrected masters come from mosaic_v3.SSUB_FOLDER."""
    d = _tmp('new_')
    try:
        out = os.path.join(d, 'out')
        boom = lambda *a, **k: (_ for _ in ()).throw(AssertionError('a weighting map was derived'))              # noqa: E731
        env = lambda *more: _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')), (pb_apply, 'wideband_pb', boom),    # noqa: E731
                                     (exclusions, 'load', lambda *a, **k: _Ex()), *more)
        _new_cells(d)
        for job, name, loss, v in ((J_R075, 'PB_deep_R075', 'PB_peak_R075', 0.5), (J_R0, 'PB_deep', 'PB_peak', 0.4),
                                   (J_V, 'PB_deep_V', 'PB_peak', 0.6)):
            with env():
                u = _unit(out, 'stage', v3.stage_unit, 'Blue', job, {})
            assert u.status == 'done', (job.label, u.status, u.reason)
            P = v3.paths(out, 'Blue', job)
            t = json.load(open(P['tiles']))
            assert {r['hrscver'] for r in t['tiles']} == {'hour-numbers-v1'} and len(t['tiles']) == 24
            m = fits.getdata(P['pb']['23h']).ravel()
            assert m[0] == 0 and abs(m[1:] - (v + 0.023)).max() < 1e-6, (job.label, name)
            h = fits.getheader(P['pb']['23h'])
            assert h['PBRESID'] == 'pb-empirical-v1' and h['PBNDATE'] == 2 and h['PBCHROM'].startswith('none')
            assert [r['passed'] for r in validate.run('mosaic_v3_tiles', P['tiles'], scope='Blue', job=job.label)] == [True] * 3
            assert MT.robust_card(P['pb']['23h'], robust=job.robust)[0] is True, MT.robust_card(P['pb']['23h'], robust=job.robust)
            if job is not J_V:                                                          # the loss of Stokes I
                assert t['tiles'][3]['pb_loss'] == os.path.join(d, 'A', '03h', 'Blue', f'{loss}_Blue.fits')
                sd = os.path.join(d, 'sd' + job.robust)
                v3._link_tree(t, 'Blue', job, sd)
                assert os.path.realpath(os.path.join(sd, '03h', f'{loss}_Blue.fits')) == t['tiles'][3]['pb_loss']
        # the map of another image
        p = os.path.join(d, 'A', '05h', 'Blue', 'PB_deep_R075_Blue.fits')
        shutil.copy(p, p + '.keep')
        shutil.copy(os.path.join(d, 'A', '05h', 'Blue', 'PB_deep_Blue.fits'), p)
        with env():
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_R075, {})
        assert u.status == 'refused' and 'not the beam map of the image' in u.reason and "'PBROBUST': ('0', '-0.75')" in u.reason, u.reason
        shutil.move(p + '.keep', p)
        # the map of the smearing loss: missing, of another weighting, of another version, a beam map; changed after the stage
        p = os.path.join(d, 'A', '05h', 'Blue', 'PB_peak_R075_Blue.fits')
        shutil.move(p, p + '.keep')
        for other, why in ((None, 'the map of the smearing loss is missing'), ('PB_peak', "'PBROBUST': ('0', '-0.75')"),
                           ('PB_deep_R075', "'PBSMEAR': (False, True)"), ('version', "'HRSCVER': ('hour-numbers-v0', 'hour-numbers-v1')")):
            if other == 'version':
                shutil.copy(p + '.keep', p)
                fits.setval(p, 'HRSCVER', value='hour-numbers-v0')
            elif other:
                shutil.copy(os.path.join(d, 'A', '05h', 'Blue', f'{other}_Blue.fits'), p)
            with env():
                u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_R075, {})
            assert u.status == 'refused' and why in u.reason and u.reason.count('G5') == 1, (other, u.reason)
        shutil.move(p + '.keep', p)
        with env():
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_R075, {})
        P = v3.paths(out, 'Blue', J_R075)
        r = json.load(open(P['tiles']))['tiles'][5]
        assert u.status == 'done' and r['pb_loss'] == p and r['pb_loss_md5'] == _md5f(p), (u.status, u.reason)
        assert u.inputs[p]['md5'] == r['pb_loss_md5'], u.inputs.get(p)
        shutil.copy(p, p + '.keep')
        _img(p, data=np.full((4, 4), 0.5, np.float32))
        GC._MD5.clear()
        ok = {x['name']: x['passed'] for x in validate.run('mosaic_v3_tiles', P['tiles'], scope='Blue', job=J_R075.label)}
        assert ok['mosaic_v3_tiles.tiles_on_disk'] is False, ok
        u = _unit(out, 'coadd', lambda u, scope, job, o: v3._tiles(u, o, scope, job), 'Blue', J_R075)
        assert u.status == 'refused' and '05h smearing loss' in u.reason, (u.status, u.reason)
        shutil.move(p + '.keep', p)
        GC._MD5.clear()
        # two co-add versions; an old co-add without PBCHROM
        _new_cells(d, ['07h'], HRSCVER='hour-numbers-v2')
        for job in (J_R075, J_V):
            with env():
                u = _unit(out, 'stage', v3.stage_unit, 'Blue', job, {})
            assert u.status == 'refused' and 'hour-numbers-v2: 1 (07h)' in u.reason, (job.label, u.reason)
        _new_cells(d, ['07h'], HRSCVER=None, PBRESID='residual_pb_v2')
        with env():
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {})
        assert u.status == 'refused' and 'PBCHROM' in u.reason, u.reason
        # striation-corrected masters outside the co-add run
        _new_cells(d, ['07h'])
        n = 'Blue_I_deep_Taper_Robust-0.75_shflux_pbcorr_dewarped_aligned_coadd_ssub-rst8_LST04h_20250809-20251029_N002.fits'
        path = _img(os.path.join(d, 'S', '04h_Blue', n), **dict(NEW, PBRESID=None))
        with env():
            assert _unit(out, 'stage', v3.stage_unit, 'Blue', J_R075, {}).status == 'done'
        with env((CFG.hybrid, 'STRIATION_RESTORED', os.path.join(d, 'S')), (CFG.mosaic_v3, 'SSUB_FOLDER', '{restored}/{lst}_{scope}')):
            u = _unit(out, 'stage', v3.stage_unit, 'Blue', J_SSUB, {('04h', 'Blue'): ['Taper_R075']})
        assert u.status == 'done', (u.status, u.reason)
        t = json.load(open(v3.paths(out, 'Blue', J_SSUB)['tiles']))
        assert t['tiles'][4]['path'] == path and t['tiles'][4]['hrscver'] == 'hour-numbers-v1' and t['tiles'][4]['pb_loss']
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_stage_placement_refusal():
    """Placement P4, the handlers of stage_plain and stage_vclean_own: a placement refusal of a weighting map (core/placement:
    the map could not be given its group) is the stage unit's refusal with the placement message - not a tile's 'G5 ... no
    weighting PB' problem, and no later LST's map is derived; no temporary file is left and no tile list is written."""
    from exopipe.phase3.core import placement as PL
    foreign = next((g for g in (0, 1, 2, 3, 4, 65534) if g not in os.getgroups() and g != os.getegid()), None)
    if os.geteuid() == 0 or foreign is None:
        print('  UNTESTED (placement refusal of a weighting map): running as root or a member of every candidate group')
        return
    d = _tmp('spr_')
    try:
        out = os.path.join(d, 'out')
        upto = LSTS[:LSTS.index('07h') + 1]
        vv = _archive(d, 'vclean', LSTS)
        for job in (J_R075, J_V):
            P = v3.paths(out, 'Blue', job)
            bad = P['pb']['07h']
            real = PL.target_attrs
            refuse = lambda dst, like=None: dict(real(dst, like), gid=foreign) if dst == bad else real(dst, like)  # noqa: E731
            calls = []
            if job is J_R075:
                ms = _masters(d, job)
                with _patched((v3, 'plan_plain', lambda scope, j: _plan(ms)), (pb_apply, 'wideband_pb', _fake_pb(calls)),
                              (PL, 'target_attrs', refuse)):
                    u = _unit(out, 'stage', v3.stage_unit, 'Blue', job, {})
            else:
                with _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')), (exclusions, 'load', lambda *a, **k: _Ex()),
                              (pb_apply, 'wideband_pb', _fake_pb_own(calls)), (PL, 'target_attrs', refuse)):
                    u = _unit(out, 'stage', v3.stage_unit, 'Blue', job, {})
            assert u.status == 'refused' and u.reason.startswith('placement:') and bad in u.reason, (job.label, u.status, u.reason)
            assert 'G5' not in u.reason and [c[1] for c in calls] == upto, (job.label, u.reason, [c[1] for c in calls])
            assert sorted(os.listdir(os.path.dirname(bad))) == [], (job.label, os.listdir(os.path.dirname(bad)))
            assert not os.path.exists(P['tiles']), job.label
        assert len(vv) == 24
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_stage_other_refusal_stays_per_lst():
    """Placement P4 fix round: the stage handlers re-raise only a PLACEMENT refusal. Any other record.Refusal from the weighting
    map's derivation - a B-30 fallback site under policy 'refuse' (core/fallback.FallbackRefused) - stays that LST's G5 problem as
    before: every other LST's map is still derived, and the unit refuses listing 'G5 07h: no weighting PB (FallbackRefused: ...)'."""
    from exopipe.phase3.core.fallback import FallbackRefused

    def at_07h(fake):
        def wideband_pb(scope, lst, master_path, **k):
            r = fake(scope, lst, master_path, **k)
            if lst == '07h':
                raise FallbackRefused('B-30 fallback site test.site: no library map - REFUSED')
            return r
        return wideband_pb
    d = _tmp('sor_')
    try:
        out = os.path.join(d, 'out')
        _archive(d, 'vclean', LSTS)
        for job in (J_R075, J_V):
            P = v3.paths(out, 'Blue', job)
            calls = []
            if job is J_R075:
                ms = _masters(d, job)
                with _patched((v3, 'plan_plain', lambda scope, j: _plan(ms)), (pb_apply, 'wideband_pb', at_07h(_fake_pb(calls)))):
                    u = _unit(out, 'stage', v3.stage_unit, 'Blue', job, {})
            else:
                with _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')), (exclusions, 'load', lambda *a, **k: _Ex()),
                              (pb_apply, 'wideband_pb', at_07h(_fake_pb_own(calls)))):
                    u = _unit(out, 'stage', v3.stage_unit, 'Blue', job, {})
            assert u.status == 'refused' and 'G5 07h: no weighting PB' in u.reason and 'FallbackRefused' in u.reason, (job.label, u.reason)
            assert [c[1] for c in calls] == LSTS, (job.label, [c[1] for c in calls])          # every other LST still derived
            assert all(os.path.exists(P['pb'][lst]) for lst in LSTS if lst != '07h'), job.label
            assert not os.path.exists(P['pb']['07h']) and not os.path.exists(P['tiles']), job.label
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 6. coadd and render ----------------------------------------------------------------------------------------------------------

def _fake_engine(calls, skip=(), missing=()):
    m = types.ModuleType('fake_coadd_jysr')
    m.BEAM_OVERRIDE, m.SKIP_CELLS = {'x': 1}, {'y'}

    def coadd_jysr(lsts, variant, band, root=None, workroot=None, last_it=None, out_dir=None, tag='', product='I', domain='jysr'):
        job = v3.Job(product, variant, ssub=bool(tag))
        calls.append(dict(lsts=list(lsts), variant=variant, band=band, tag=tag, product=product, domain=domain,
                          override=dict(m.BEAM_OVERRIDE)))
        for lst in lsts:
            assert os.path.exists(os.path.join(root, lst, job.engine_name(band)))
            assert os.path.exists(os.path.join(root, lst, 'PB_deep_R075_Blue.fits' if job.robust == 'R075' else 'PB_deep_Blue.fits'))
            print(f'[{lst}] MISSING' if lst in missing else f'[{lst}] CORRUPT-FLAT (sigma=0) -- skipped' if lst in skip
                  else f'[{lst}] added (omega_zen=1e-5 sr)', flush=True)
        stem = f'{job.stem}_{band}'
        ns = int(CFG.mosaic_coadd.NSIDE)
        names = ([f'healpix_{stem}{tag}_jybeam_nside{ns}.fits', f'healpix_PBeff_{stem}{tag}_nside{ns}.fits'] if domain == 'jybeam'
                 else [f'healpix_{stem}{tag}_jysr_nside{ns}.fits', f'healpix_PSF_{stem}{tag}_nside{ns}.fits'])
        for i, n in enumerate(names):
            _hpx(os.path.join(out_dir, n), np.arange(12) + i + (10 if domain == 'jybeam' else 0), FREQ=7.0e7,
                 **({} if i else {'BUNIT': 'Jy/beam' if domain == 'jybeam' else 'Jy/sr'}))     # the engine's BUNIT (coadd_jysr 290)
        return None, None
    m.coadd_jysr = coadd_jysr
    return m


def _fake_bp(calls):
    """A stand-in band_products module (healpy is absent in CI): build records its call and writes the outputs."""
    bp = types.ModuleType('fake_band_products')
    bp.build = _fake_build(calls)
    return bp


def _fake_build(calls):
    def build(variant, hpx_dir, suffix, out, bands=(), moll_W=0, car_cdelt=0, dec_cut=None, product='I'):
        calls.append(dict(variant=variant, suffix=suffix, bands=list(bands), product=product, dec_cut=dec_cut,
                          links=sorted(os.listdir(hpx_dir))))
        label = variant if product == 'I' else 'V_deep_Taper_R0_clean'
        for b in bands:
            for proj in ('Mollweide', 'RADec'):
                h = fits.Header({'BUNIT': 'Jy/sr' if suffix.endswith('jysr') else 'Jy/beam'})   # band_products: the map's BUNIT
                fits.PrimaryHDU(np.zeros((2, 2), np.float32), header=h).writeto(os.path.join(out, f'{b}_{label}{suffix}_{proj}.fits'))
    return build


def test_coadd_and_render_units():
    d = _tmp('co_')
    try:
        out, work = os.path.join(d, 'out'), os.path.join(d, 'work')
        sel = {('04h', 'Blue'): ['Taper_R075']}
        assert _stage_plain(d, out, J_R075)[0].status == 'done'
        _archive(d, 'ssub', ['04h'])
        with _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')), BESIDE, (exclusions, 'load', lambda *a, **k: _Ex())):
            assert _unit(out, 'stage', v3.stage_unit, 'Blue', J_SSUB, sel).status == 'done'
        for job in (J_R075, J_SSUB):
            calls = []
            with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', _fake_engine(calls)), _no_content_tests():
                u = _unit(out, 'coadd', v3.coadd_unit, 'Blue', job, work)
            assert u.status == 'done', (u.status, u.reason)
            assert [(c['domain'], c['tag'], c['product'], c['override']) for c in calls] == \
                [(dm, job.tag, 'I', {}) for dm in ('jysr', 'jybeam')] and calls[0]['lsts'] == LSTS
            P = v3.paths(out, 'Blue', job)
            for k in ('jysr', 'psf', 'jybeam', 'pbeff'):
                assert os.path.exists(P[k]) and u.meta['md5'][k] == _md5f(P[k]), k
            assert os.listdir(work) == [] and u.meta['tiles_md5'] == _md5f(P['tiles'])
            assert {o['ctx']['scope'] for o in u.outputs} == {'Blue'} and u.outputs[0]['ctx']['tag'] == job.tag
        calls = []
        for action in ('skip-and-record', 'refuse'):               # every staged LST a tile, whatever v2's TILE_GUARD_ACTION
            with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', _fake_engine(calls, skip=('13h',))), _no_content_tests(), \
                    _patched((CFG.mosaic, 'TILE_GUARD_ACTION', action)):
                u = _unit(out, 'coadd', v3.coadd_unit, 'Blue', J_R075, work)
            assert u.status == 'refused' and 'G9' in u.reason and '13h' in u.reason, (u.status, u.reason)
            assert not os.path.exists(v3.paths(out, 'Blue', J_R075)['jysr'])
        with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', _fake_engine(calls)), _no_content_tests(), \
                _patched((exclusions, 'load', lambda *a, **k: _Ex({('05h', '2025-10-29')}))):
            u = _unit(out, 'coadd', v3.coadd_unit, 'Blue', J_R075, work)
        assert u.status == 'refused' and 'G1' in u.reason and '05h 2025-10-29' in u.reason, u.reason
        with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', _fake_engine(calls, missing=('02h',))), _no_content_tests():
            u = _unit(out, 'coadd', v3.coadd_unit, 'Blue', J_R075, work)
        assert u.status == 'refused' and 'G3/G5' in u.reason and '02h' in u.reason, u.reason
        with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', _fake_engine(calls)), _no_content_tests():
            assert _unit(out, 'coadd', v3.coadd_unit, 'Blue', J_R075, work).status == 'done'
        # render
        bc = []
        with _fake_module('exopipe.phase3.lib.mosaic.band_products', _fake_bp(bc)), _no_content_tests():
            u = _unit(out, 'render', v3.render_unit, 'Blue', J_SSUB, work)
        assert u.status == 'done', (u.status, u.reason)
        assert [(c['suffix'], c['product'], c['bands']) for c in bc] == [('_ssub-rst8_jysr', 'I', ['Blue']),
                                                                         ('_ssub-rst8_jybeam', 'I', ['Blue'])]
        assert bc[0]['links'] == sorted(os.path.basename(v3.paths(out, 'Blue', J_SSUB)[k]) for k in ('jysr', 'jybeam', 'psf'))
        assert bc[0]['dec_cut'] == CFG.mosaic_render.RENDER_DEC_CUT_DEG
        for p, _c in v3.outputs_of('render', out, 'Blue', J_SSUB):
            assert os.path.exists(p), p
        assert os.listdir(work) == []
        with _fake_module('exopipe.phase3.lib.mosaic.band_products', _fake_bp(bc)), _no_content_tests(), \
                _patched((exclusions, 'load', lambda *a, **k: _Ex({('04h', '2025-08-09')}))):
            u = _unit(out, 'render', v3.render_unit, 'Blue', J_SSUB, work)
        assert u.status == 'refused' and 'G1' in u.reason and '04h 2025-08-09' in u.reason, u.reason
        _stage_plain(d, out, J_R075)                              # a new tile list: the R075 coadd must be redone first
        with open(v3.paths(out, 'Blue', J_R075)['tiles'], 'a') as f:
            f.write(' ')
        with _fake_module('exopipe.phase3.lib.mosaic.band_products', _fake_bp(bc)), _no_content_tests():
            u = _unit(out, 'render', v3.render_unit, 'Blue', J_R075, work)
        assert u.status == 'refused' and 'another tile list' in u.reason, (u.status, u.reason)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 6b. pkcorr and content (PR-6c) -----------------------------------------------------------------------------------------------

def _hpx_read(path):
    return np.asarray(fits.getdata(path, 1)['SIGNAL'], np.float32).ravel()


def _fake_run_band(calls, verdict='pass', refuse=None, curve='x\n'):
    from exopipe.phase3.lib.mosaic import pkcorr as PK

    def run_band(root, band, variant, out, lsts, rounds, tag, mos_c, psf, scratch, nside, record_dir=None):
        calls.append(dict(band=band, variant=variant, lsts=list(lsts), rounds=rounds, tag=tag, nside=nside, n=len(mos_c),
                          links=sorted(os.listdir(os.path.join(root, lsts[0]))), scratch=os.path.isdir(scratch)))
        if refuse:
            raise PK.InjectionRefusal(refuse)
        nm = PK.names(variant, band, tag, nside)
        P = {k: os.path.join(out, f) for k, f in nm.items()}
        _hpx(P['map'], np.full(12, 0.9), NSIDE=nside, ORDERING='RING', BUNIT='', SINJ=50.0, NROUNDS=rounds)
        open(P['curve'], 'w').write(curve)
        open(P['recovery'], 'w').write('x\n')
        res = dict(rounds=rounds, rec_median=0.9, rec_min=0.9, rec_max=0.9, ra_scatter_median_mad=0.01,
                   map=os.path.join(record_dir, nm['map']), test_pkcorr=dict(verdict=verdict, nodes=60, missing_or_few_rounds=[],
                                                                            out_of_range=[], max_map_err=0.0))
        json.dump(res, open(P['json'], 'w'))
        return P, res
    return run_band


def _fake_content(calls, t, result='PASS', read=None):
    """content.run / run_random stand-ins: record the call, return a report per domain that read the listed tiles (or read)."""
    good = [dict(lst=r['lst'], file=os.path.realpath(r['path']), pb=os.path.realpath(r['pb']), symlink=True) for r in t['tiles']]

    def run(maps, root, variant, band, parents, n=None):
        calls.append(('run', variant, band, list(maps), parents, sorted(os.listdir(os.path.join(root, '00h')))))
        return {dom: dict(map=m, variant=variant, band=band, domain=dom, n_tiles=24, n_sources=150, median_ratio=1.002, p05=0.97,
                          p95=1.03, frac_within_5pct=0.95, read=[dict(x) for x in (read or good)], result=result)
                for dom, m in maps.items()}

    def run_random(maps, root, variant, band, product='Vclean', n=None, seed=None):
        calls.append(('run_random', variant, band, list(maps), product, sorted(os.listdir(os.path.join(root, '00h')))))
        return {dom: dict(map=m, variant=variant, band=band, domain=dom, product=product, test='random-identity', n_tiles=24,
                          n_positions=2000, scale=1.0, median_absdiff_over_scale=0.01, p90_absdiff_over_scale=0.05, seed=20261110,
                          read=[dict(x) for x in (read or good)], result=result) for dom, m in maps.items()}
    return run, run_random


def test_pkcorr_and_content_units():
    from exopipe.phase3.lib.mosaic import content as CT
    from exopipe.phase3.lib.mosaic import pkcorr as PK
    d = _tmp('pc_')
    try:
        out, work = os.path.join(d, 'out'), os.path.join(d, 'work')
        par = os.path.join(d, 'parents')
        os.makedirs(par)
        open(os.path.join(par, 'master_R075_00h_Blue.gaul.csv'), 'w').write('# none\n')
        with _patched((CFG.mosaic_coadd, 'NSIDE', 1), (CFG.mosaic_content, 'PARENTS', par), _pinned_union(par)):
            assert _stage_plain(d, out, J_R075)[0].status == 'done' and _stage_plain(d, out, J_R0)[0].status == 'done'
            _archive(d, 'vclean', LSTS)
            with _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')), (pb_apply, 'wideband_pb', _fake_pb([]))):
                assert _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {}).status == 'done'
            eng = _fake_engine([])
            for job in (J_R075, J_V):
                with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _no_content_tests():
                    assert _unit(out, 'coadd', v3.coadd_unit, 'Blue', job, work).status == 'done'
            # pkcorr of the plain Stokes I map: MP run_band on the co-added Jy/sr + PSF maps, the staged tiles under the engine's names
            P = v3.paths(out, 'Blue', J_R075)
            calls = []
            with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _no_content_tests(), \
                    _patched((PK, 'run_band', _fake_run_band(calls)), (PK, 'read_map', _hpx_read)):
                u = _unit(out, 'pkcorr', v3.pkcorr_unit, 'Blue', J_R075, work)
            assert u.status == 'done', (u.status, u.reason)
            c = calls[0]
            assert (c['band'], c['variant'], c['rounds'], c['tag'], c['nside'], c['n'], c['lsts']) == (
                'Blue', 'Taper_R075', 5, '', 1, 12, LSTS) and c['scratch'], c
            assert c['links'] == ['I_deep_Taper_R075_pbcorr_Blue.fits', 'PB_deep_R075_Blue.fits'], c['links']
            for k in ('map', 'curve', 'recovery', 'json'):
                assert os.path.exists(P[f'pkcorr_{k}']) and u.meta['md5'][k] == _md5f(P[f'pkcorr_{k}']), k
            assert os.path.basename(P['pkcorr_map']) == 'healpix_PKCORR_I_deep_Taper_R075_Blue_nside1.fits'
            assert os.listdir(work) == [] and not [f for f in os.listdir(v3.unit_dir(out, 'Blue', J_R075)) if f.startswith('.tmp')]
            assert {os.path.abspath(P[k]) for k in ('jysr', 'psf')} <= set(u.inputs) and u.meta['tiles_md5'] == _md5f(P['tiles'])
            # an injection refusal; a failed test_pkcorr removes the outputs (v3.run); a night excluded since the stage; other weights
            for patch, want in (((PK, 'run_band', _fake_run_band([], refuse='tiles not added')), 'tiles not added'),
                                ((exclusions, 'load', lambda *a, **k: _Ex({('07h', '2025-08-09')})), '07h 2025-08-09'),
                                ((CFG.mosaic_coadd, 'PB_FEATHER_START', float(CFG.mosaic_coadd.PB_FEATHER_START) + 0.05), 'weights now')):
                with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _no_content_tests(), \
                        _patched((PK, 'run_band', _fake_run_band([])), (PK, 'read_map', _hpx_read)), _patched(patch):
                    u = _unit(out, 'pkcorr', v3.pkcorr_unit, 'Blue', J_R075, work)
                assert u.status == 'refused' and want in u.reason and not os.path.exists(P['pkcorr_map']), (want, u.status, u.reason)
            with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _patched((exclusions, 'load', lambda *a, **k: _Ex())), \
                    _patched((PK, 'run_band', _fake_run_band([], verdict='fail')), (PK, 'read_map', _hpx_read)):
                v3.run(_args(stages='pkcorr', scopes='Blue', products='I', variants='Taper_R075', striation='without', work=work),
                       record.Run('mosaic', ['test'], out, CFG))
            r = record.load_record(out, v3.STEP, v3.unit_name('pkcorr', 'Blue', J_R075))
            assert r['status'] != 'done' and 'test_pkcorr' in str(r['reason']), (r['status'], r['reason'])
            assert not any(os.path.exists(P[f'pkcorr_{k}']) for k in ('map', 'curve', 'recovery', 'json'))
            # content, Stokes I: TEST 1 of both domains in one reading of the tiles, then TEST 2
            t = json.load(open(P['tiles']))
            calls = []
            run, run_random = _fake_content(calls, t)
            with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _patched((CT, 'run', run), (CT, 'run_random', run_random)):
                u = _unit(out, 'content', v3.content_unit, 'Blue', J_R075, work)
            assert u.status == 'done', (u.status, u.reason)
            assert calls == [('run', 'Taper_R075', 'Blue', ['jysr', 'jybeam'], par,
                              ['I_deep_Taper_R075_pbcorr_Blue.fits', 'PB_deep_R075_Blue.fits'])], calls
            rep = json.load(open(P['content']))
            assert rep['jysr']['provenance_matches_tiles'] and [x['md5'] for x in rep['jybeam']['provenance']] == [
                r['md5'] for r in t['tiles']] and 'read' not in rep['jysr']
            assert sorted(x['name'] for x in u.tests if x['name'].startswith('TEST')) == ['TEST1.jybeam', 'TEST1.jysr', 'TEST2.jybeam', 'TEST2.jysr']
            assert u.meta['md5'] == {'content': hashlib.md5(open(P['content'], 'rb').read()).hexdigest()}
            assert [x['passed'] for x in validate.run('mosaic_content_report', P['content'], n_tiles=24)] == [True]
            # content, Stokes V: TEST 1R (random positions), product Vclean, the V tiles with the Robust 0 weighting maps
            PV = v3.paths(out, 'Blue', J_V)
            tv = json.load(open(PV['tiles']))
            calls = []
            run, run_random = _fake_content(calls, tv)
            with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _patched((CT, 'run', run), (CT, 'run_random', run_random)):
                u = _unit(out, 'content', v3.content_unit, 'Blue', J_V, work)
            assert u.status == 'done', (u.status, u.reason)
            assert calls == [('run_random', 'Taper_R0', 'Blue', ['jysr', 'jybeam'], 'Vclean',
                              ['PB_deep_Blue.fits', 'V_deep_Taper_R0_clean_pbcorr_Blue.fits'])], calls
            assert sorted(x['name'] for x in u.tests if x['name'].startswith('TEST')) == ['TEST1R.jybeam', 'TEST1R.jysr', 'TEST2.jybeam', 'TEST2.jysr']
            assert u.outputs[0]['class'] == 'mosaic_content_random_report' and 'parents' not in u.meta
            assert u.meta['md5'] == {'content': hashlib.md5(open(PV['content'], 'rb').read()).hexdigest()}
            assert [x['passed'] for x in validate.run('mosaic_content_random_report', PV['content'], n_tiles=24)] == [True]
            # TEST 1R fails; TEST 2: a tile the test did not read: the unit does not end done, the report is removed (v3.run)
            good = [dict(lst=r['lst'], file=os.path.realpath(r['path']), pb=os.path.realpath(r['pb']), symlink=True) for r in tv['tiles']]
            for kw, name in ((dict(result='FAIL'), 'TEST1R'), (dict(read=good[1:]), 'TEST2')):
                run, run_random = _fake_content([], tv, **kw)
                with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _patched((CT, 'run_random', run_random)), \
                        _patched((exclusions, 'load', lambda *a, **k: _Ex())):
                    v3.run(_args(stages='content', scopes='Blue', products='Vclean', work=work), record.Run('mosaic', ['test'], out, CFG))
                r = record.load_record(out, v3.STEP, v3.unit_name('content', 'Blue', J_V))
                assert r['status'] != 'done' and name in str(r['reason']) and not os.path.exists(PV['content']), (name, r['reason'])
            with _patched((CFG.mosaic_content, 'PARENTS', os.path.join(d, 'none'))), \
                    _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _patched((CT, 'run', run)):
                u = _unit(out, 'content', v3.content_unit, 'Blue', J_R075, work)
            assert u.status == 'refused' and 'no parent catalog' in u.reason, (u.status, u.reason)
            with open(PV['jybeam'], 'ab') as f:                         # a map changed since the coadd
                f.write(b'\0' * 2880)
            with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _patched((CT, 'run_random', run_random)):
                u = _unit(out, 'content', v3.content_unit, 'Blue', J_V, work)
            assert u.status == 'refused' and 'changed since the coadd' in u.reason, (u.status, u.reason)
    finally:
        shutil.rmtree(d, ignore_errors=True)


@contextlib.contextmanager
def _fake_healpy():
    """A healpy stand-in for content.run_random: 6 pixels; a disc north of Dec 0 is pixels 0-2, south of it pixels 3-5."""
    hp = types.ModuleType('healpy')
    hp.UNSEEN = -1.6375e30
    hp.get_nside = lambda m: 1
    hp.ang2vec = lambda ra, dec, lonlat=True: (ra, dec)
    hp.query_disc = lambda nside, vec, r: np.array([0, 1, 2]) if vec[1] >= 0 else np.array([3, 4, 5])
    old = sys.modules.get('healpy', 'absent')
    sys.modules['healpy'] = hp
    try:
        yield hp
    finally:
        if old == 'absent':
            sys.modules.pop('healpy', None)
        else:
            sys.modules['healpy'] = old


def test_run_random_arithmetic():
    """TEST 1R (MT run_random): seeded positions (the same in each domain), the map's disc fully finite, the co-add weights of the
    tiles, scale = 1.4826 x MAD of the recomputed means, PASS limits; product passed to the tiles."""
    from exopipe.phase3.lib.mosaic import content as CT
    made = []

    class _T:
        def __init__(self, root, lst, variant, band, product='I'):
            made.append(product)
            self.ok, self.h = True, {'BMAJ': 1.0}
            self.k = int(lst[:2])
            self.read = dict(lst=lst, file=f'/t/{lst}', pb=f'/p/{lst}', symlink=True)

        def aperture(self, ra, dec, R, domain):
            return (1.0 + 0.02 * np.sin(np.radians(ra)) + (0.5 if domain == 'jybeam' else 0.0), 1.0 + self.k)

    d = _tmp('rr_')
    try:
        for lst in ('00h', '01h'):
            os.makedirs(os.path.join(d, lst))
        maps = {'jysr': np.array([1, 1, 1, np.nan, 1, 1], float), 'jybeam': np.array([1.5, 1.5, 1.5, 1, 1, np.nan])}
        with _fake_healpy(), _patched((CT, 'Tile', _T), (CT, '_read_map', lambda p: maps[p])):
            rep = CT.run_random({'jysr': 'jysr', 'jybeam': 'jybeam'}, d, 'Taper_R0', 'Blue', product='Vclean', n=40, seed=7)
            C = CFG.mosaic_content
            rng = np.random.default_rng(7)
            smin = np.sin(np.radians(float(C.DEC_MIN) + 3 * 1.0))
            pos = []
            while len(pos) < 40:
                ra, dec = rng.uniform(0, 360), np.degrees(np.arcsin(rng.uniform(smin, 1)))
                if dec >= 0:
                    pos.append(ra)
            e = np.array([1.0 + 0.02 * np.sin(np.radians(ra)) for ra in pos])
            dd = np.abs(1.0 - e)
            scale = 1.4826 * np.median(np.abs(e - np.median(e)))
            for dom in ('jysr', 'jybeam'):
                r = rep[dom]
                assert r['n_positions'] == 40 and r['n_tiles'] == 2 and r['product'] == 'Vclean' and r['seed'] == 7, r
                assert abs(r['scale'] - scale) < 1e-12 and abs(r['median_absdiff_over_scale'] - np.median(dd) / scale) < 1e-9, r
                assert abs(r['p90_absdiff_over_scale'] - np.percentile(dd, 90) / scale) < 1e-9
                assert r['result'] == 'FAIL' and len(r['read']) == 2               # 40 positions < RAND_MIN_POSITIONS
            assert set(made) == {'Vclean'}
            with _patched((C, 'RAND_MIN_POSITIONS', 40), (C, 'RAND_MED_MAX', 10.0), (C, 'RAND_P90_MAX', 10.0)):
                assert CT.run_random({'jysr': 'jysr'}, d, 'Taper_R0', 'Blue', n=40, seed=7)['jysr']['result'] == 'PASS'
            with _patched((C, 'RAND_TRIES_PER_POSITION', 1)):                # draws run out: fewer positions than asked
                assert CT.run_random({'jysr': 'jysr'}, d, 'Taper_R0', 'Blue', n=40, seed=7)['jysr']['n_positions'] < 40
        empty = _tmp('rr0_')
        with _fake_healpy():
            r = CT.run_random({'jysr': 'x'}, empty, 'Taper_R0', 'Blue')['jysr']
        assert (r['n_positions'], r['n_tiles'], r['result']) == (0, 0, 'FAIL')
        shutil.rmtree(empty, ignore_errors=True)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_content_random_report_class():
    d = _tmp('rc_')
    try:
        pv = [dict(lst=x, file=f'/x/{x}', pb=f'/p/{x}', md5='0' * 32, symlink=True) for x in LSTS]
        r = dict(n_positions=2000, median_absdiff_over_scale=0.02, p90_absdiff_over_scale=0.08, result='PASS', provenance=pv,
                 provenance_matches_tiles=True)
        p = os.path.join(d, 'c.json')
        for rep, ok, msg in (({'jysr': r, 'jybeam': r}, True, 'TEST 1R and TEST 2 pass'),
                             ({'jysr': r}, False, 'jybeam: missing'),
                             ({'jysr': r, 'jybeam': dict(r, p90_absdiff_over_scale=0.2)}, False, 'jybeam TEST 1R'),
                             ({'jysr': dict(r, n_positions=1499), 'jybeam': r}, False, 'jysr TEST 1R: 1499 positions'),
                             ({'jysr': r, 'jybeam': dict(r, provenance=pv[1:])}, False, 'jybeam TEST 2: 23 links')):
            json.dump(rep, open(p, 'w'))
            res = validate.run('mosaic_content_random_report', p, n_tiles=24)
            assert [x['passed'] for x in res] == [ok] and msg in res[0]['detail'], (msg, res)
        C = CFG.mosaic_content                                         # MT 150-157, the seed; 10 x its positions (MT: 200, 150)
        assert (C.RAND_N, C.RAND_SEED, C.RAND_TRIES_PER_POSITION, C.RAND_MIN_POSITIONS, C.RAND_MED_MAX, C.RAND_P90_MAX) == (
            2000, 20261110, 50, 1500, 0.05, 0.15)
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 7. the CLI -------------------------------------------------------------------------------------------------------------------

def test_cli_dispatch():
    from exopipe.phase3.config import ConfigRefusal
    from exopipe.phase3.lib.mosaic import v5
    from exopipe.phase3.steps import mosaic as SM
    ns = lambda: types.SimpleNamespace(out_root='/nonexistent')            # noqa: E731
    assert 'needs --out' in _raises(ConfigRefusal, SM.default_out, _args(generation='v3'))
    seen = []
    with _patched((v3, 'run', lambda args, run: seen.append('v3') or 0), (v5, 'run', lambda args, run: seen.append('v5') or 0),
                  (SM, '_start_gates', lambda run, **k: None)):
        assert SM.run(_args(generation='v3', products='Vclean', variants='Taper_R0', striation='with'), ns()) == 0 and seen == ['v3']
        for k, val in (('lsts', '04h'), ('weightings', 'R075'), ('hybrid_out', '/h'), ('jobs', 'x'), ('domains', 'jysr')):
            e = _raises(ValueError, SM.run, _args(generation='v3', **{k: val}), ns())
            assert '--' + k.replace('_', '-') in e, (k, e)
        e = _raises(ValueError, SM.run, _args(generation='v3', workers=2), ns())
        assert '--workers 2' in e and 'disjoint --scopes' in e
        assert '--striation' in _raises(ValueError, SM.run, _args(generation='v5', striation='with', weightings=None, hybrid_out=None,
                                                                  lsts=None, jobs=None, domains=None, list_jobs=False,
                                                                  keep_stage=False), ns())
        assert '--striation is a --generation v3 option' in _raises(
            ValueError, SM.run, _args(generation='v2', striation='both', weightings=None, hybrid_out=None, jobs=None,
                                      list_jobs=False), ns())
        assert seen == ['v3']
    import argparse
    p = argparse.ArgumentParser()
    SM.add_arguments(p)
    a = p.parse_args(['--generation', 'v3', '--striation', 'without', '--products', 'I,Vclean', '--stages', 'stage,coadd'])
    assert (a.generation, a.striation, a.products) == ('v3', 'without', 'I,Vclean')


def test_render_vclean_names():
    """With healpy: band_products renders a Stokes V map under production's name, its beam from the V PSF map."""
    try:
        import healpy  # noqa: F401
    except ImportError:
        print('  (healpy absent: render of a Stokes V map not run)')
        return
    from exopipe.phase3.lib.mosaic import band_products as BP
    d = _tmp('bp_')
    try:
        n = 16
        npix = 12 * n * n
        _hpx(os.path.join(d, 'healpix_V_deep_Taper_R0_clean_Blue_jysr_nside16.fits'), np.ones(npix), BUNIT='Jy/sr', NSIDE=n,
             ORDERING='RING', PIXTYPE='HEALPIX')
        _hpx(os.path.join(d, 'healpix_PSF_V_deep_Taper_R0_clean_Blue_jysr_nside2048.fits'), np.ones(npix))
        seen = []
        with _patched((BP, '_beam_arcmin', lambda hpx_dir, variant, b, suffix='', pre=None: seen.append(pre) or 9.0)):
            os.rename(os.path.join(d, 'healpix_V_deep_Taper_R0_clean_Blue_jysr_nside16.fits'),
                      os.path.join(d, 'healpix_V_deep_Taper_R0_clean_Blue_jysr_nside2048.fits'))
            BP.build('Taper_R0', d, '_jysr', os.path.join(d, 'r'), bands=['Blue'], moll_W=360, car_cdelt=1.0, dec_cut=-30.0,
                     product='Vclean')
        assert seen == ['V_deep_Taper_R0_clean']
        for proj in ('Mollweide', 'RADec'):
            h = fits.getheader(os.path.join(d, 'r', f'Blue_V_deep_Taper_R0_clean_jysr_{proj}.fits'))
            assert h['VARIANT'] == 'V_deep_Taper_R0_clean' and h['DECMIN'] == -30.0
        _raises(ValueError, BP.build, 'Taper_R0', d, '_jysr', d, bands=['Blue'], product='Q')
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_version_cards():
    from exopipe.phase3.lib.mosaic import gen_common as GC
    d = _tmp('ver_')
    try:
        def tiles(**odd):
            cards = dict(FLUXVER='fluxcorr-v3 = fluxcorr-v2 x HRSCALE', HRSCVER='hour-numbers-v1')
            return [dict(lst=x, path=_img(os.path.join(d, f'{x}.fits'), **{**cards, **(odd if x == '05h' else {})})) for x in LSTS]
        assert {k: v[0] for k, v in GC.version_cards(tiles()).items()} == {'FLUXVER': 'fluxcorr-v3', 'HRSCVER': 'hour-numbers-v1'}
        for odd in (dict(FLUXVER='fluxcorr-v2'), dict(HRSCVER='hour-numbers-v0'), dict(LEAKVER='iv-leakage-v5')):
            try:
                GC.version_cards(tiles(**odd))
                assert False, odd
            except RuntimeError as e:
                assert '05h' in str(e) and next(iter(odd)) in str(e), e
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 7. conform and tables (PR-6d) ------------------------------------------------------------------------------------------------

_A = '_allsky_20241218-20251029_N024.fits'
ARCH_V3 = {   # the archived FEATHER3 Blue products (mosaic/Run_FEATHER3_20241218-20251029/Blue/<I|V>/<sub>/), listed 2026-11-19
    J_R075: {('healpix', f'Blue_I_deep_Taper_Robust-0.75_{x}{_A}') for x in (
        'coadd_mosaic_feather_pbmap', 'coadd_mosaic_jybeam_feather', 'pbcorr_coadd_mosaic_feather_pkcorr',
        'pbcorr_coadd_mosaic_feather_psfmap', 'pbcorr_coadd_mosaic_jysr_feather')}
    | {(k, f'Blue_I_deep_Taper_Robust-0.75_{x}_{t}{_A}') for k, t in (('mollweide', 'molrender'), ('radec', 'carrender'))
       for x in ('coadd_mosaic_jybeam_feather', 'pbcorr_coadd_mosaic_jysr_feather')},
    J_SSUB: {('healpix', f'Blue_I_deep_Taper_Robust-0.75_{x}{_A}') for x in (
        'coadd_ssub-rst8_mosaic_feather_pbmap', 'coadd_ssub-rst8_mosaic_jybeam_feather', 'pbcorr_coadd_ssub-rst8_mosaic_feather_pkcorr',
        'pbcorr_coadd_ssub-rst8_mosaic_feather_psfmap', 'pbcorr_coadd_ssub-rst8_mosaic_jysr_feather')}
    | {(k, f'Blue_I_deep_Taper_Robust-0.75_{x}_{t}{_A}') for k, t in (('mollweide', 'molrender'), ('radec', 'carrender'))
       for x in ('coadd_ssub-rst8_mosaic_jybeam_feather', 'pbcorr_coadd_ssub-rst8_mosaic_jysr_feather')},
    J_V: {('healpix', f'Blue_V_deep_Taper_Robust+0.0_vclean_{x}{_A}') for x in (
        'coadd_mosaic_feather_pbmap', 'coadd_mosaic_jybeam_feather', 'pbcorr_coadd_mosaic_feather_psfmap',
        'pbcorr_coadd_mosaic_jysr_feather')}
    | {(k, f'Blue_V_deep_Taper_Robust+0.0_vclean_{x}_{t}{_A}') for k, t in (('mollweide', 'molrender'), ('radec', 'carrender'))
       for x in ('coadd_mosaic_jybeam_feather', 'pbcorr_coadd_mosaic_jysr_feather')}}


def test_conform_names_equal_archive():
    from astropy.time import Time
    from exopipe.phase3.lib.mosaic import conform_v3 as CF
    t0, t1 = Time('2024-12-18T03:04:12.100').mjd, Time('2025-10-29T08:21:24.560').mjd
    for job, want in ARCH_V3.items():
        nm = CF.names('Blue', job, v3.paths('/o', 'Blue', job), t0, t1, 24)
        assert {(sub, n) for _s, sub, n, _p in nm.values()} == want, (job, sorted(nm))
        assert [k for k, v in nm.items() if v[3]] == ['jysr', 'jysr_mollweide', 'jysr_radec', 'psfmap'] + (
            ['pkcorr'] if job.product == 'I' else [])                                                        # PBCORR
    assert CF.names('18MHz', J_R0, v3.paths('/o', '18MHz', J_R0), t0, t1, 24)['jysr'][2] == \
        '18MHz_I_deep_Taper_Robust+0.0_pbcorr_coadd_mosaic_jysr_feather_allsky_20241218-20251029_N024.fits'
    assert CF.subdir('/s', 'Blue', J_V, 'radec') == '/s/Blue/V/radec'
    # the co-adds' names: the archive's own run, or the run they go to when they are read before they are archived
    arch = CFG.paths.PHASE3_ARCHIVE_ROOT
    t = {'lst': '04h', 'path': '/work/by_name/04h/Blue/x.fits'}
    for run, to, want, start in ((f'{arch}/Coadd/Run_a', None, '/work/by_name/04h/Blue/x.fits', 'Coadd/Run_a '),
                                 ('/work/by_name', f'{arch}/Coadd/Run_b', f'{arch}/Coadd/Run_b/04h/Blue/x.fits', 'Coadd/Run_b ')):
        with _patched((CFG.mosaic, 'INPUT_COADD_RUN', run), (CFG.mosaic, 'INPUT_COADD_ARCHIVED', to)):
            assert CF.provbas().startswith(start) and CF.master_file(t, 'Blue') == want, (CF.provbas(), CF.master_file(t, 'Blue'))
    # the archived pkcorr_curves.csv order: variants in mosaic_v3.VARIANTS order, then band, then version
    rows = [['Taper_R0', 'Blue', '-30.0', 'plain'], ['Taper_R075', 'Blue', '-30.0', 'ssub-rst8'], ['Taper_R075', 'Blue', '-30.0', 'plain'],
            ['Taper_R075', '82MHz', '-28.0', 'plain'], ['Taper_R075', '82MHz', '-30.0', 'plain']]
    assert sorted(rows, key=CF.curve_sort) == [rows[3], rows[4], rows[2], rows[1], rows[0]]


@contextlib.contextmanager
def _healpy_nside1():
    """A healpy stand-in for conform_v3.thermnoi: read_map reads the SIGNAL column; NSIDE 1 pixels 0-3 lie at Dec +41.8 deg (inside the
    zenith strip), 4-7 at 0, 8-11 at -41.8."""
    hp = types.ModuleType('healpy')

    def read_map(path, memmap=False):
        assert memmap is False
        with fits.open(path, memmap=False) as h:
            return np.asarray(h[1].data['SIGNAL'], np.float32).ravel()
    hp.read_map = read_map
    hp.npix2nside = lambda npix: int(round((npix / 12) ** 0.5))
    hp.pix2ang = lambda nside, ip: (np.array([np.arccos(2 / 3)] * 4 + [np.pi / 2] * 4 + [np.arccos(-2 / 3)] * 4)[ip], np.zeros(len(ip)))
    old = sys.modules.get('healpy')
    sys.modules['healpy'] = hp
    try:
        yield hp
    finally:
        if old is None:
            sys.modules.pop('healpy', None)
        else:
            sys.modules['healpy'] = old


CURVE = 'dec,rec_median,rec_mad,n,n_rounds\r\n-30.0,0.8255,0.0159,5,5\r\n-28.0,0.8303,0.0195,5,5\r\n'


def _v3_chain(d):
    """Blue Taper R-0.75 and Vclean through stage .. content (NSIDE 1) with stand-ins whose files a conform can stamp: 12 x 12 noise
    masters with time cards, weighting maps of 0.5. Returns (out, work, {variant: masters}, the parents dir)."""
    from exopipe.phase3.lib.mosaic import content as CT
    from exopipe.phase3.lib.mosaic import pkcorr as PK
    out, work = os.path.join(d, 'out'), os.path.join(d, 'work')
    par = os.path.join(d, 'parents')
    os.makedirs(par)
    open(os.path.join(par, 'master_R075_00h_Blue.gaul.csv'), 'w').write('# none\n')
    ms = {}
    for job in (J_R075, J_R0):
        u, ms[job.variant], _c = _stage_plain(d, out, job, big=True)
        assert u.status == 'done', (u.status, u.reason)
    _archive(d, 'vclean', LSTS, data=_noise(99), **_time_cards(3))
    with _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')), (pb_apply, 'wideband_pb', _fake_pb([], shape=(12, 12)))):
        assert _unit(out, 'stage', v3.stage_unit, 'Blue', J_V, {}).status == 'done'
    eng = _fake_engine([])
    for job in (J_R075, J_V):
        with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _no_content_tests():
            assert _unit(out, 'coadd', v3.coadd_unit, 'Blue', job, work).status == 'done'
        with _fake_module('exopipe.phase3.lib.mosaic.band_products', _fake_bp([])), _no_content_tests():
            assert _unit(out, 'render', v3.render_unit, 'Blue', job, work).status == 'done'
        run, run_random = _fake_content([], json.load(open(v3.paths(out, 'Blue', job)['tiles'])))
        with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _patched((CT, 'run', run), (CT, 'run_random', run_random)), \
                _patched((CFG.mosaic_content, 'PARENTS', par), _pinned_union(par)):
            assert _unit(out, 'content', v3.content_unit, 'Blue', job, work).status == 'done'
    with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _no_content_tests(), \
            _patched((PK, 'run_band', _fake_run_band([], curve=CURVE)), (PK, 'read_map', _hpx_read)):
        assert _unit(out, 'pkcorr', v3.pkcorr_unit, 'Blue', J_R075, work).status == 'done'
    return out, work, ms, eng


def _arch_tables(d, scopes, sel):
    """An archive run whose tables hold a row for every job of scopes (old numbers), plus the two carried selection tables."""
    from exopipe.phase3.lib.mosaic import conform_v3 as CF
    from exopipe.phase3.lib.mosaic import conform_v5 as CF5
    run = os.path.join(d, 'ARCH', 'Run_FEATHER3_20241218-20251029')
    td = os.path.join(run, 'tables')
    os.makedirs(td)
    si, sv, cu = [], [], []
    for sc in scopes:
        for j in v3.jobs_for(sc, ('I', 'Vclean'), 'both', CFG.mosaic_v3.VARIANTS, sel):
            for dom in ('jybeam', 'jysr'):
                m = os.path.basename(v3.paths('/o', sc, j)[dom])
                if j.product == 'I':
                    si.append([m, j.variant, sc, dom, '24', '200', '0.99', '0.98', '1.01', '1.0', 'PASS'])
                else:
                    sv.append([m, sc, dom, '24', '200', '0.02', '0.05', 'PASS'])
            if j.product == 'I':
                cu += [[j.variant, sc, dec, '0.8', '0.01', '5', '5', 'ssub-rst8' if j.ssub else 'plain'] for dec in ('-30.0', '-28.0')]
    CF5._write(os.path.join(td, 'summary.csv'), list(CF.SUMMARY_COLS), sorted(si))
    CF5._write(os.path.join(td, 'summary_vclean.csv'), list(CF.VCLEAN_COLS), sorted(sv))
    CF5._write(os.path.join(td, 'pkcorr_curves.csv'), list(CF.CURVE_COLS), sorted(cu, key=CF.curve_sort))
    for name in CFG.mosaic_v3.TABLES_CARRIED:
        open(os.path.join(td, name), 'w').write('lst,band,variant\n04h,Blue,Taper_R075\n')
    return run


def test_conform_and_tables_units():
    from exopipe.phase3.lib.mosaic import conform_v3 as CF
    from exopipe.phase3.lib.mosaic import conform_v5 as CF5
    d = _tmp('cf_')
    try:
        with _patched((CFG.mosaic_coadd, 'NSIDE', 1)):
            out, work, ms, eng = _v3_chain(d)
            sel = {('04h', 'Blue'): ['Taper_R075']}
            arun = _arch_tables(d, ('18MHz', 'Blue'), sel)

            def conform(job, plans=None):
                pl = plans or ms
                with _fake_module('exopipe.phase3.lib.mosaic.coadd_jysr', eng), _healpy_nside1(), \
                        _patched((v3, 'plan_plain', lambda scope, j: _plan(pl[j.variant]))), \
                        _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')), (CFG.mosaic_v3, 'ARCHIVE_RUN', arun),
                                 (CFG.mosaic, 'INPUT_COADD_ARCHIVED', None)):
                    return _unit(out, 'conform', v3.conform_unit, 'Blue', job, sel)
            P, PV = v3.paths(out, 'Blue', J_R075), v3.paths(out, 'Blue', J_V)
            u = conform(J_R075)                                           # THERMNOI: the scope's Stokes V conform runs first
            assert u.status == 'refused' and 'Stokes V conform unit of the scope' in u.reason, u.reason
            rv = record.record_path(out, v3.STEP, v3.unit_name('content', 'Blue', J_V))
            keep = open(rv).read()
            r = json.loads(keep)
            r['tests'][0]['passed'] = False
            json.dump(r, open(rv, 'w'))
            u = conform(J_V)                                              # a failed Stokes V content test refuses (THERMNOI's source)
            open(rv, 'w').write(keep)
            assert u.status == 'refused' and 'holds failed test' in u.reason, u.reason
            u = conform(J_V)
            assert u.status == 'done', (u.status, u.reason)
            therm = u.meta['thermnoi']['jy_per_beam']
            assert abs(therm - 1.4826 * 1.0 * 2.5) < 1e-6, therm       # V jysr [0, 1, 2, 3] in the strip: MAD 1; PSF [1, 2, 3, 4]: 2.5
            assert sorted(u.meta['thermnoi']['md5']) == sorted([PV['jysr'], PV['psf']])
            sv = {k: x['path'] for k, x in u.meta['products'].items()}
            assert len(sv) == 8 and 'pkcorr' not in sv and all('/Blue/V/' in x for x in sv.values())
            assert u.meta['versions'] == {'FLUXVER': 'fluxcorr-v3', 'LEAKVER': 'iv-leakage-v5'}, u.meta['versions']
            assert all(fits.getheader(x, 0)['LEAKVER'] == 'iv-leakage-v5' for x in sv.values())
            with fits.open(sv['jysr'], memmap=False) as h:
                h0 = h[0].header
                assert h0['STOKES'] == 'V' and h0['THERMNOI'] == float(f'{therm:.16G}') and '_vclean_' in h0['PRODNAME']
                assert list(h['PROVENANCE'].data['FILE'])[0].endswith('_vclean_shflux_pbcorr_dewarped_aligned_coadd_LST00h_'
                                                                         '20250809-20251029_N002.fits')
            u = conform(J_R075)
            assert u.status == 'done', (u.status, u.reason)
            assert not [x for x in u.tests if not x['passed']] and sum(x['cls'] == 'mosaic_v3_product' for x in u.tests) == 9, u.tests
            staged = {k: x['path'] for k, x in u.meta['products'].items()}
            assert sorted(staged) == sorted(['jysr', 'jysr_mollweide', 'jysr_radec', 'jybeam', 'pbmap', 'jybeam_mollweide',
                                             'jybeam_radec', 'psfmap', 'pkcorr'])
            assert all(os.path.dirname(os.path.dirname(x)) == os.path.join(P['conform'], 'Blue', 'I') for x in staged.values())
            assert u.meta['thermnoi'] == {'jy_per_beam': therm, 'md5': {PV[k]: _md5f(PV[k]) for k in ('jysr', 'psf')}}
            n0 = os.path.basename(staged['jysr'])
            assert n0.startswith('Blue_I_deep_Taper_Robust-0.75_pbcorr_coadd_mosaic_jysr_feather_allsky_') and n0.endswith('_N024.fits')
            with fits.open(staged['jysr'], memmap=False) as h:
                h0, h1, pv = h[0].header, h[1].header, h['PROVENANCE'].data
                assert h0['PRODNAME'] == n0 == h1['PRODNAME'] and h0['NSTACK'] == 24 and h0['THERMNOI'] == float(f'{therm:.16G}')
                with _patched((CFG.mosaic, 'INPUT_COADD_RUN', os.path.join(d, 'A')), (CFG.mosaic, 'INPUT_COADD_ARCHIVED', None)):
                    pb = CF.provbas()
                assert h0['STOKES'] == 'I' and h0['BUNIT'] == 'Jy/sr' and h0['PROVBAS'] == pb and pb.endswith(' master headers')
                assert list(pv['FILE']) == [os.path.realpath(ms['Taper_R075'][x]) for x in LSTS]
                assert ' '.join(h0['HISTORY']).count('Mosaic Run_FEATHER3_20241218-20251029: 24 constituent masters') == 1
                assert np.array_equal(h[1].data['SIGNAL'], fits.getdata(P['jysr'], 1)['SIGNAL'])
            with fits.open(staged['jybeam'], memmap=False) as h:
                assert h[1].header['PSFMAP'] == os.path.basename(staged['psfmap']) and h[0].header['PBCORR'] is False
            for k in ('pkcorr', 'jysr_mollweide', 'pbmap'):
                assert fits.getheader(staged[k], 0)['THERMNOI'] == float(f'{therm:.16G}'), k
            assert u.meta['tables']['curve'][0] == P['pkcorr_curve'] and u.meta['tables']['version'] == 'plain'
            # refusals: a master replaced since the stage (HG13); a render record of earlier code (no md5); a failed test upstream;
            # a file changed since its stage; a Stokes V map changed since the Stokes V conform; no Stokes V conform record
            m2 = dict(ms, Taper_R075=dict(ms['Taper_R075'], **{'05h': ms['Taper_R075']['05h'].replace('_N002', '_N003')}))
            u = conform(J_R075, m2)
            assert u.status == 'refused' and 'HG13' in u.reason and '05h' in u.reason and not os.path.exists(P['conform']), u.reason
            for st, edit, want in (('render', lambda r: r['meta'].pop('md5'), 'recorded no md5'),
                                   ('content', lambda r: r['tests'][0].update(passed=False), 'holds failed test'),
                                   ('pkcorr', lambda r: r['tests'].clear(), 'lacks the test')):
                rp = record.record_path(out, v3.STEP, v3.unit_name(st, 'Blue', J_R075))
                keep = open(rp).read()
                r = json.loads(keep)
                edit(r)
                json.dump(r, open(rp, 'w'))
                u = conform(J_R075)
                open(rp, 'w').write(keep)
                assert u.status == 'refused' and want in u.reason, (st, u.status, u.reason)
            keep = open(P['render_jysr_radec'], 'rb').read()
            open(P['render_jysr_radec'], 'ab').write(b'\0' * 2880)
            u = conform(J_R075)
            open(P['render_jysr_radec'], 'wb').write(keep)
            assert u.status == 'refused' and 'changed since its stage' in u.reason, u.reason
            keep = open(PV['psf'], 'rb').read()
            open(PV['psf'], 'ab').write(b'\0' * 2880)
            u = conform(J_R075)
            open(PV['psf'], 'wb').write(keep)
            assert u.status == 'refused' and 'changed since the Stokes V conform of Blue' in u.reason, u.reason
            vr = record.record_path(out, v3.STEP, v3.unit_name('conform', 'Blue', J_V))
            os.rename(vr, vr + '.x')
            u = conform(J_R075)
            os.rename(vr + '.x', vr)
            assert u.status == 'refused' and 'Stokes V conform unit of the scope, which is not done' in u.reason, u.reason
            assert conform(J_R075).status == 'done'
            # tables: the archived tables with this run's rows (Blue R-0.75 and Vclean) replaced, in the archived order
            run = record.Run('mosaic', ['test'], out, CFG)

            def tables(**patch):
                with _patched((CFG.mosaic_v3, 'ARCHIVE_RUN', arun), (CFG.mosaic_v3, 'SCOPES', ('18MHz', 'Blue')),
                              (v3, 'striation_selection', lambda: sel)), run.unit(v3.TABLES_UNIT, stage='tables') as u:
                    v3.tables_unit(u, out)
                return u
            u = tables()
            assert u.status == 'done', (u.status, u.reason)
            td = v3.tables_dir(out)
            assert sorted(os.listdir(td)) == sorted(['pkcorr_curves.csv', 'summary.csv', 'summary_vclean.csv'] +
                                                    list(CFG.mosaic_v3.TABLES_CARRIED))
            assert u.meta['rows'] == {'summary.csv': 10, 'summary_vclean.csv': 4, 'pkcorr_curves.csv': 10}, u.meta['rows']
            assert u.meta['md5'] == {n: _md5f(os.path.join(td, n)) for n in os.listdir(td)}, u.meta['md5']   # the push takes these
            h, rows = CF5._read(os.path.join(td, 'summary.csv'))
            assert [x[0] for x in rows] == sorted(x[0] for x in rows)
            new = [x for x in rows if x[6] == '1.002']
            assert sorted(x[0] for x in new) == [f'healpix_I_deep_Taper_R075_Blue_{dm}_nside1.fits' for dm in ('jybeam', 'jysr')]
            h, rows = CF5._read(os.path.join(td, 'pkcorr_curves.csv'))
            assert [tuple(x[:2] + x[-1:]) for x in rows][::2] == [('Taper_R075', '18MHz', 'plain'), ('Taper_R075', 'Blue', 'plain'),
                                                                  ('Taper_R075', 'Blue', 'ssub-rst8'), ('Taper_R0', '18MHz', 'plain'),
                                                                  ('Taper_R0', 'Blue', 'plain')]
            assert rows[2] == ['Taper_R075', 'Blue', '-30.0', '0.8255', '0.0159', '5', '5', 'plain'] and rows[4][3] == '0.8'
            h, rows = CF5._read(os.path.join(td, 'summary_vclean.csv'))
            assert [x[5] for x in rows if x[1] == 'Blue'] == ['0.01', '0.01'] and [x[5] for x in rows if x[1] == '18MHz'] == ['0.02', '0.02']
            for name in CFG.mosaic_v3.TABLES_CARRIED:
                assert _md5f(os.path.join(td, name)) == _md5f(os.path.join(arun, 'tables', name))
            assert not [x for x in u.tests if not x['passed']] and sum(x['cls'] == 'mosaic_v3_table' for x in u.tests) == 5
            # an archived table without a job's rows refuses (completeness); no done conform unit refuses
            sp = os.path.join(arun, 'tables', 'summary.csv')
            hh, rr = CF5._read(sp)
            CF5._write(sp, hh, [x for x in rr if not x[0].startswith('healpix_I_deep_Taper_R0_18MHz_jysr')])
            u = tables()
            assert u.status == 'refused' and 'rows missing' in u.reason and 'Taper_R0_18MHz_jysr' in u.reason, u.reason
            assert not os.path.exists(td)
            # a new archive run has no tables: this run's rows alone, complete or refused; the carried tables come from the selection's run
            new = ((CFG.mosaic_v3, 'ARCHIVE_RUN', os.path.join(d, 'ARCH', 'Run_new')),
                   (CFG.hybrid, 'STRIATION_SELECTION', os.path.join(arun, 'tables', CFG.mosaic_v3.TABLES_CARRIED[0])))
            for scopes, variants in ((('Blue',), ('Taper_R075',)), (('Blue',), ('Taper_R075', 'Taper_R0')), (('18MHz', 'Blue'), ('Taper_R075',))):
                with _patched(*new, (CFG.mosaic_v3, 'SCOPES', scopes), (CFG.mosaic_v3, 'VARIANTS', variants),
                              (v3, 'striation_selection', lambda: {})), run.unit(v3.TABLES_UNIT, stage='tables') as u:
                    v3.tables_unit(u, out)
                if len(scopes) == len(variants) == 1:
                    assert u.status == 'done' and u.meta['rows'] == {'summary.csv': 2, 'summary_vclean.csv': 2, 'pkcorr_curves.csv': 2}, (
                        u.status, u.reason, u.meta.get('rows'))
                    assert u.meta['base_tables'].startswith('none') and len(os.listdir(td)) == 3 + len(CFG.mosaic_v3.TABLES_CARRIED)
                else:
                    assert u.status == 'refused' and 'rows missing' in u.reason and not os.path.exists(td), (u.status, u.reason)
            os.makedirs(os.path.join(d, 'ARCH', 'Run_new'))                   # the run is there and its tables are not: never a new run
            with _patched(*new, (CFG.mosaic_v3, 'SCOPES', ('Blue',)), (CFG.mosaic_v3, 'VARIANTS', ('Taper_R075',)),
                          (v3, 'striation_selection', lambda: {})), run.unit(v3.TABLES_UNIT, stage='tables') as u:
                v3.tables_unit(u, out)
            assert u.status == 'refused' and 'is missing' in u.reason and not os.path.exists(td), (u.status, u.reason)
            shutil.rmtree(P['conform'])
            for j in (J_R075, J_V):
                os.remove(record.record_path(out, v3.STEP, v3.unit_name('conform', 'Blue', j)))
            u = tables()
            assert u.status == 'refused' and 'no done conform unit' in u.reason, u.reason
    finally:
        shutil.rmtree(d, ignore_errors=True)


# ---- 8. the co-add's reprojections (coadd_jysr) give the numbers of the reproject package -----------------------
def test_reprojection_equals_reproject():
    import healpy as hp
    import reproject
    from astropy.wcs import WCS
    from exopipe.phase3.lib.mosaic import coadd_jysr as M

    def grid(ra, dec, n, cdelt):
        w = WCS(naxis=2)
        w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ['RA---SIN', 'DEC--SIN'], [ra, dec], [n / 2, n / 2], [-cdelt, cdelt]
        return w
    n, nside = 300, 64
    tile, common = grid(359.2, 37.24, n, 0.4), grid(7.5, 37.2158, n + 20, 0.39)     # both reach over the horizon and over RA 0
    d = np.random.default_rng(1).normal(size=(n, n)).astype(np.float32)
    was, M.NSIDE = M.NSIDE, nside
    try:
        ref, _ = reproject.reproject_interp((d, tile), common, shape_out=(n + 20, n + 20), order='bilinear')
        got, _ = M.reproject_interp((d, tile), common, shape_out=(n + 20, n + 20), order='bilinear')
        assert np.array_equal(ref, got, equal_nan=True) and np.isfinite(ref).sum() > 0.7 * n * n
        a = np.nan_to_num(ref).astype(np.float32)
        full = np.nan_to_num(reproject.reproject_to_healpix((a, common), 'icrs', nside=nside, order='bilinear')[0])
        sky, _ = M.reproject_to_healpix((a, common), 'icrs', nside=nside, order='bilinear')
        assert sky.dtype == full.dtype and np.array_equal(sky, full) and (full != 0).mean() > 0.4
        px = np.concatenate([hp.query_disc(nside, hp.ang2vec(ra, dec, lonlat=True), np.radians(3.0))
                             for ra, dec in ((0.1, 40.0), (7.5, 37.2), (95.0, 60.0), (300.0, -10.0), (187.5, -37.0))])
        with M.only_pixels(px):
            b, _ = M.reproject_interp((d, tile), common, shape_out=(n + 20, n + 20), order='bilinear')
            few, _ = M.reproject_to_healpix((np.nan_to_num(b).astype(np.float32), common), 'icrs', nside=nside, order='bilinear')
            assert 'within' in _raises(RuntimeError, M.only_pixels(px).__enter__)
        assert np.array_equal(few[px], full[px]) and (full[px] != 0).sum() > 100
        rest = np.ones(few.size, bool)
        rest[px] = False
        assert not few[rest].any() and M.ONLY is None and not M._WHERE
        tan, slant = common.deepcopy(), common.deepcopy()           # another projection would lose pixels without a word
        tan.wcs.ctype = ['RA---TAN', 'DEC--TAN']
        slant.wcs.set_pv([(2, 1, 0.0), (2, 2, 0.3)])
        for w in (tan, slant):
            assert 'only RA---SIN' in _raises(ValueError, M.reproject_to_healpix, (a, w), 'icrs', nside=nside, order='bilinear')
            assert 'only RA---SIN' in _raises(ValueError, M.reproject_interp, (d, w), common, shape_out=(n, n), order='bilinear')
            assert 'only RA---SIN' in _raises(ValueError, M.reproject_interp, (d, tile), w, shape_out=(n, n), order='bilinear')
    finally:
        M.NSIDE = was
        M._WHERE.clear()


def test_places_without_weight():
    """One LST hour has no weight around a false compact source: inside the circle all four maps are those without that hour, outside
    they are unchanged, and the other weighting, the other scopes and Stokes V keep their weight. Without a ruling nothing changes."""
    import contextlib
    import io
    import tempfile
    import healpy as hp
    from astropy.io import fits
    from astropy.wcs import WCS
    from exopipe.phase3.config import CFG
    from exopipe.phase3.lib.mosaic import coadd_jysr as M
    from exopipe.phase3.lib.mosaic import content as CT
    from exopipe.phase3.lib.mosaic import steps_common as SC
    cc = CFG.mosaic_coadd
    was_ruling, was = cc.NO_WEIGHT_RULING, {k: getattr(M, k) for k in SC.engine_globals()}
    n, cdelt, nside, bad = 800, 0.15, 128, (80.141, 24.132)
    hours, rng = ['00h', '04h', '23h'], np.random.default_rng(3)
    j, i = np.mgrid[:n, :n]
    with tempfile.TemporaryDirectory() as root:
        for h in hours:
            w = WCS(naxis=2)
            w.wcs.ctype, w.wcs.crval = ['RA---SIN', 'DEC--SIN'], [15 * (int(h[:2]) + 0.5), 37.2158]
            w.wcs.crpix, w.wcs.cdelt = [n / 2 + 0.5, n / 2 + 0.5], [-cdelt, cdelt]
            r = np.radians(np.hypot(i - n / 2 + 0.5, j - n / 2 + 0.5) * cdelt)
            pb = np.where(r < 1, np.sqrt(np.clip(1 - r ** 2, 0, None)) ** 1.5, 0).astype('f4')
            hd = w.to_header()
            hd.update(BMAJ=0.4, BMIN=0.35, BPA=0.0, BUNIT='Jy/beam', RESTFRQ=70.8e6)
            os.makedirs(f'{root}/{h}')
            for v, tok in (('R075', '_R075'), ('R0', '')):
                a = rng.normal(size=(n, n)).astype('f4') / np.where(pb > .05, pb, 1)
                if h == '23h':
                    x, y = (int(round(float(q))) for q in w.all_world2pix(*bad, 0))
                    assert pb[y, x] > 0.12, pb[y, x]
                    a[y - 1:y + 2, x - 1:x + 2] = -300
                for name, d in ((f'I_deep_Taper_{v}_pbcorr_69MHz', a), (f'PB_deep{tok}_69MHz', pb)):
                    fits.writeto(f'{root}/{h}/{name}.fits', d, hd)

        def maps(lsts, variant='Taper_R075'):
            out = {}
            for dom in ('jysr', 'jybeam'):
                with contextlib.redirect_stdout(io.StringIO()):
                    M.coadd_jysr(lsts, variant, '69MHz', root=root, out_dir=f'{root}/out', domain=dom)
                for f in sorted(os.listdir(f'{root}/out')):
                    with fits.open(f'{root}/out/{f}', memmap=False) as hh:
                        out[f] = (np.array(hh[1].data['SIGNAL']), hh[1].header.copy())
                shutil.rmtree(f'{root}/out')
            assert len(out) == 4
            return out

        def bind(ruling):
            cc.NO_WEIGHT_RULING = ruling
            for k, val in SC.engine_globals().items():
                setattr(M, k, val)
            M.NSIDE, M.GRID_N, M.CDELT = nside, n, cdelt
            M._WHERE.clear()
        try:
            bind(None)
            assert M.NO_WEIGHT_PLACES == [] and M.no_weight_places('23h', 'Taper_R075', '69MHz') == []
            before, without, before_r0 = maps(hours), maps(hours[:2]), maps(hours, 'Taper_R0')
            bind('R-TEST')
            assert len(M.NO_WEIGHT_PLACES) == 22 and len(M.no_weight_places('23h', 'Taper_R075', '69MHz')) == 6
            for a in (('23h', 'Taper_R0', '69MHz'), ('22h', 'Taper_R075', '69MHz'), ('23h', 'Taper_R075', '82MHz'),
                      ('23h', 'Taper_R0', '69MHz', 'Vclean')):
                assert M.no_weight_places(*a) == [], a
            after, after_r0 = maps(hours), maps(hours, 'Taper_R0')
            pix = np.array(hp.pix2vec(nside, np.arange(hp.nside2npix(nside)))).T
            far = np.min([np.degrees(np.arccos(np.clip(pix @ hp.ang2vec(*p, lonlat=True), -1, 1)))
                          for p in M.no_weight_places('23h', 'Taper_R075', '69MHz')], axis=0)
            edge = 1.5 * cdelt / 0.2                      # the bilinear step from the image to the sky map, at 11 deg elevation
            inside, outside = far < M.NO_WEIGHT_DEG - edge, far > M.NO_WEIGHT_DEG + edge
            assert inside.sum() > 50
            for f in before:
                (b, hb), (a, ha), wo = before[f], after[f], without[f][0]
                assert np.allclose(a[inside], wo[inside], rtol=1e-6, equal_nan=True) and np.array_equal(a[outside], b[outside], equal_nan=True), f
                assert not np.allclose(a[inside], b[inside], equal_nan=True) and np.array_equal(np.isfinite(a), np.isfinite(b)), f
                assert (ha['NOWGTN'], ha['NOWGTDEG']) == (6, 2.0) and 'NOWGTN' not in hb, f
            for f, (b, hb) in before_r0.items():
                assert np.array_equal(b, after_r0[f][0], equal_nan=True) and 'NOWGTN' not in after_r0[f][1]
            t = CT.Tile(root, '23h', 'Taper_R075', '69MHz')
            assert t.aperture(*bad, 1.0, 'jybeam')[1] == 0 < t.aperture(bad[0] - 4, bad[1] + 6, 1.0, 'jybeam')[1]
            assert CT.Tile(root, '04h', 'Taper_R075', '69MHz').aperture(*bad, 1.0, 'jybeam')[1] > 0
        finally:
            cc.NO_WEIGHT_RULING = was_ruling
            for k, val in was.items():
                setattr(M, k, val)
            M._WHERE.clear()


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_') and callable(fn):
            fn()
            print(f'{name}: ok')
    print('all mosaic v3 tests passed')
